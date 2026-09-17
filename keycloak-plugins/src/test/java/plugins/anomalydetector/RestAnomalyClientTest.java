package plugins.anomalydetector;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.concurrent.CompletableFuture;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.SessionTelemetry;
import plugins.anomalydetector.service.RestAnomalyClient;

class RestAnomalyClientTest {

  private HttpClient httpClient;
  private ObjectMapper objectMapper;
  private AnomalyConfig config;
  private RestAnomalyClient client;

  @BeforeEach
  void setUp() {
    httpClient = mock(HttpClient.class);
    objectMapper = new ObjectMapper();
    config =
        AnomalyConfig.builder()
            .apiUrl("http://localhost:8000/score")
            .timeoutMs(200)
            .failOpen(true)
            .build();
    client = new RestAnomalyClient(config, httpClient, objectMapper);
  }

  @Test
  @DisplayName("Should successfully score session when REST endpoint returns 200 OK")
  void testSuccessfulScoreAsync() {
    SessionTelemetry telemetry =
        SessionTelemetry.builder()
            .hour(14.0)
            .dayOfWeek(2.0)
            .geoDistance(10.0)
            .sessionDuration(120.0)
            .resourceAccessCount(5.0)
            .failedLoginCount(0.0)
            .dataTransferMb(1.0)
            .concurrentSessions(1.0)
            .actionCount(10.0)
            .isPrivileged(false)
            .userId("u1")
            .realmId("r1")
            .build();

    String responseJson =
        """
        {
          "is_anomaly": false,
          "reconstruction_error": 0.0845,
          "threshold": 0.5123,
          "is_privileged": false,
          "model_group": "standard",
          "top_signal": "session_duration",
          "top_signal_error": 0.021,
          "feature_attribution": {
            "session_duration": 0.021
          }
        }
        """;

    @SuppressWarnings("unchecked")
    HttpResponse<String> httpResponse = mock(HttpResponse.class);
    when(httpResponse.statusCode()).thenReturn(200);
    when(httpResponse.body()).thenReturn(responseJson);

    when(httpClient.sendAsync(any(HttpRequest.class), any(HttpResponse.BodyHandler.class)))
        .thenReturn(CompletableFuture.completedFuture(httpResponse));

    AnomalyScoreResult result = client.scoreAsync(telemetry).join();

    assertThat(result.isAnomaly()).isFalse();
    assertThat(result.reconstructionError()).isEqualTo(0.0845);
    assertThat(result.threshold()).isEqualTo(0.5123);
    assertThat(result.modelGroup()).isEqualTo("standard");
    assertThat(result.topSignal()).isEqualTo("session_duration");
  }

  @Test
  @DisplayName("Should fail-open on HTTP 500 error response")
  void testHttp500FailOpen() {
    SessionTelemetry telemetry =
        SessionTelemetry.builder()
            .hour(10.0)
            .dayOfWeek(1.0)
            .isPrivileged(true)
            .userId("admin-user")
            .build();

    @SuppressWarnings("unchecked")
    HttpResponse<String> httpResponse = mock(HttpResponse.class);
    when(httpResponse.statusCode()).thenReturn(500);
    when(httpResponse.body()).thenReturn("Internal Server Error");

    when(httpClient.sendAsync(any(HttpRequest.class), any(HttpResponse.BodyHandler.class)))
        .thenReturn(CompletableFuture.completedFuture(httpResponse));

    AnomalyScoreResult result = client.scoreAsync(telemetry).join();

    assertThat(result.isAnomaly()).isFalse();
    assertThat(result.isPrivileged()).isTrue();
    assertThat(result.modelGroup()).isEqualTo("privileged");
    assertThat(result.topSignal()).contains("fail-open");
  }

  @Test
  @DisplayName("Should fail-open on connection timeout or network outage")
  void testNetworkOutageFailOpen() {
    SessionTelemetry telemetry =
        SessionTelemetry.builder().isPrivileged(false).userId("user-offline").build();

    CompletableFuture<HttpResponse<String>> failedFuture = new CompletableFuture<>();
    failedFuture.completeExceptionally(new IOException("Connection refused"));

    when(httpClient.sendAsync(any(HttpRequest.class), any(HttpResponse.BodyHandler.class)))
        .thenReturn(failedFuture);

    AnomalyScoreResult result = client.scoreAsync(telemetry).join();

    assertThat(result.isAnomaly()).isFalse();
    assertThat(result.topSignal()).contains("fail-open");
  }
}
