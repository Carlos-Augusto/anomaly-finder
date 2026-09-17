package plugins.anomalydetector.service;

import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.jboss.logging.Logger;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.SessionTelemetry;

/**
 * Asynchronous REST client for scoring session telemetry via FastAPI /predict or /score endpoint.
 *
 * <p>Enforces strict non-blocking HTTP requests, connection pooling, socket timeouts, and fail-open
 * resilience to prevent any degradation of core Keycloak login flows.
 */
public class RestAnomalyClient implements AnomalyScoringClient {

  private static final Logger LOG = Logger.getLogger(RestAnomalyClient.class);

  private final AnomalyConfig config;
  private final HttpClient httpClient;
  private final ObjectMapper objectMapper;
  private final ExecutorService executor;
  private final boolean ownsExecutor;

  public RestAnomalyClient(AnomalyConfig config) {
    this(
        config,
        Executors.newCachedThreadPool(
            r -> {
              Thread t = new Thread(r, "anomaly-rest-client");
              t.setDaemon(true);
              return t;
            }),
        true);
  }

  public RestAnomalyClient(AnomalyConfig config, ExecutorService executor, boolean ownsExecutor) {
    this.config = config;
    this.executor = executor;
    this.ownsExecutor = ownsExecutor;
    this.objectMapper =
        new ObjectMapper().configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false);

    this.httpClient =
        HttpClient.newBuilder()
            .version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofMillis(config.timeoutMs()))
            .executor(this.executor)
            .build();
  }

  public RestAnomalyClient(AnomalyConfig config, HttpClient httpClient, ObjectMapper objectMapper) {
    this.config = config;
    this.httpClient = httpClient;
    this.objectMapper =
        objectMapper != null
            ? objectMapper
            : new ObjectMapper()
                .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false);
    this.executor = null;
    this.ownsExecutor = false;
  }

  @Override
  public CompletableFuture<AnomalyScoreResult> scoreAsync(SessionTelemetry telemetry) {
    if (telemetry == null) {
      return CompletableFuture.completedFuture(
          AnomalyScoreResult.failOpen(false, "Null telemetry payload"));
    }

    try {
      String jsonBody = objectMapper.writeValueAsString(telemetry);
      HttpRequest request =
          HttpRequest.newBuilder()
              .uri(URI.create(config.apiUrl()))
              .header("Content-Type", "application/json")
              .header("Accept", "application/json")
              .timeout(Duration.ofMillis(config.timeoutMs()))
              .POST(HttpRequest.BodyPublishers.ofString(jsonBody))
              .build();

      return httpClient
          .sendAsync(request, HttpResponse.BodyHandlers.ofString())
          .orTimeout(config.timeoutMs(), TimeUnit.MILLISECONDS)
          .thenApply(
              response -> {
                if (response.statusCode() >= 200 && response.statusCode() < 300) {
                  try {
                    return objectMapper.readValue(response.body(), AnomalyScoreResult.class);
                  } catch (Exception e) {
                    LOG.warnf(
                        "Failed to parse scoring response JSON: %s. Response body: %s",
                        e.getMessage(), response.body());
                    if (config.failOpen()) {
                      return AnomalyScoreResult.failOpen(
                          telemetry.isPrivileged(), "JSON parse error: " + e.getMessage());
                    }
                    throw new RuntimeException("JSON parse error: " + e.getMessage(), e);
                  }
                } else {
                  String errMsg =
                      String.format(
                          "HTTP %d from %s: %s",
                          response.statusCode(), config.apiUrl(), response.body());
                  LOG.warnf("Scoring REST API returned non-200 status: %s", errMsg);
                  if (config.failOpen()) {
                    return AnomalyScoreResult.failOpen(telemetry.isPrivileged(), errMsg);
                  }
                  throw new RuntimeException(errMsg);
                }
              })
          .exceptionally(
              ex -> {
                LOG.warnf(
                    "REST anomaly scoring failed for user '%s': %s",
                    telemetry.userId(), ex.getMessage());
                if (config.failOpen()) {
                  return AnomalyScoreResult.failOpen(telemetry.isPrivileged(), ex.getMessage());
                }
                throw new RuntimeException("REST anomaly scoring failed", ex);
              });
    } catch (Exception e) {
      LOG.warnf("Failed to initiate REST scoring request: %s", e.getMessage());
      if (config.failOpen()) {
        return CompletableFuture.completedFuture(
            AnomalyScoreResult.failOpen(telemetry.isPrivileged(), e.getMessage()));
      }
      CompletableFuture<AnomalyScoreResult> future = new CompletableFuture<>();
      future.completeExceptionally(e);
      return future;
    }
  }

  @Override
  public AnomalyScoreResult score(SessionTelemetry telemetry) {
    try {
      return scoreAsync(telemetry).get(config.timeoutMs(), TimeUnit.MILLISECONDS);
    } catch (Exception e) {
      LOG.warnf("Synchronous REST scoring timed out or failed: %s", e.getMessage());
      if (config.failOpen()) {
        boolean isPriv = telemetry != null && telemetry.isPrivileged();
        return AnomalyScoreResult.failOpen(isPriv, e.getMessage());
      }
      throw new RuntimeException("Synchronous REST scoring failed", e);
    }
  }

  @Override
  public void close() {
    if (ownsExecutor && executor != null && !executor.isShutdown()) {
      executor.shutdown();
      try {
        if (!executor.awaitTermination(500, TimeUnit.MILLISECONDS)) {
          executor.shutdownNow();
        }
      } catch (InterruptedException e) {
        executor.shutdownNow();
        Thread.currentThread().interrupt();
      }
    }
  }
}
