package plugins.anomalydetector.service;

import java.util.concurrent.CompletableFuture;
import org.jboss.logging.Logger;
import org.keycloak.events.Event;
import org.keycloak.events.admin.AdminEvent;
import org.keycloak.models.KeycloakSession;
import org.keycloak.models.KeycloakSessionFactory;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.SessionTelemetry;

/**
 * Core business logic service orchestrating feature extraction, dual-mode anomaly scoring, and
 * security alert handling with strict fail-open guarantees.
 */
public class AnomalyDetectionService implements AutoCloseable {

  private static final Logger LOG = Logger.getLogger(AnomalyDetectionService.class);

  private final AnomalyConfig config;
  private final KeycloakSessionFeatureExtractor featureExtractor;
  private final AnomalyScoringClient scoringClient;
  private final AnomalyAlertHandler alertHandler;

  public AnomalyDetectionService(AnomalyConfig config) {
    this(
        config,
        new KeycloakSessionFeatureExtractor(),
        createScoringClient(config),
        new AnomalyAlertHandler());
  }

  public AnomalyDetectionService(
      AnomalyConfig config,
      KeycloakSessionFeatureExtractor featureExtractor,
      AnomalyScoringClient scoringClient,
      AnomalyAlertHandler alertHandler) {
    this.config = config;
    this.featureExtractor = featureExtractor;
    this.scoringClient = scoringClient;
    this.alertHandler = alertHandler;
  }

  public void setSessionFactory(KeycloakSessionFactory sessionFactory) {
    if (this.alertHandler != null) {
      this.alertHandler.setSessionFactory(sessionFactory);
    }
  }

  private static AnomalyScoringClient createScoringClient(AnomalyConfig config) {
    if (config != null && AnomalyConfig.MODE_EMBEDDED.equalsIgnoreCase(config.mode())) {
      return new EmbeddedOnnxAnomalyClient(config);
    }
    return new RestAnomalyClient(config);
  }

  /**
   * Evaluates a user authentication event asynchronously.
   *
   * @param session active KeycloakSession for feature extraction
   * @param event intercepted user Event
   * @return CompletableFuture resolving to AnomalyScoreResult
   */
  public CompletableFuture<AnomalyScoreResult> processEventAsync(
      KeycloakSession session, Event event) {
    if (event == null) {
      return CompletableFuture.completedFuture(
          AnomalyScoreResult.failOpen(false, "Null user event"));
    }

    try {
      SessionTelemetry telemetry = featureExtractor.extractFromEvent(session, config, event);
      return scoringClient
          .scoreAsync(telemetry)
          .thenApply(
              result -> {
                try {
                  alertHandler.handleAlert(telemetry, result);
                } catch (Exception e) {
                  LOG.warnf(
                      "Alert handler failed for user '%s': %s", telemetry.userId(), e.getMessage());
                }
                return result;
              })
          .exceptionally(
              ex -> {
                LOG.warnf(
                    "Anomaly detection pipeline failed for event '%s': %s",
                    event.getId(), ex.getMessage());
                return AnomalyScoreResult.failOpen(telemetry.isPrivileged(), ex.getMessage());
              });
    } catch (Exception e) {
      LOG.warnf("Error during event feature extraction: %s", e.getMessage());
      return CompletableFuture.completedFuture(AnomalyScoreResult.failOpen(false, e.getMessage()));
    }
  }

  /** Evaluates a user authentication event synchronously. */
  public AnomalyScoreResult processEvent(KeycloakSession session, Event event) {
    try {
      SessionTelemetry telemetry = featureExtractor.extractFromEvent(session, config, event);
      AnomalyScoreResult result = scoringClient.score(telemetry);
      if (session != null) {
        alertHandler.handleAlert(session, telemetry, result);
      } else {
        alertHandler.handleAlert(telemetry, result);
      }
      return result;
    } catch (Exception e) {
      LOG.warnf("Synchronous event processing failed: %s", e.getMessage());
      return AnomalyScoreResult.failOpen(false, e.getMessage());
    }
  }

  /**
   * Evaluates an administrative event asynchronously.
   *
   * @param session active KeycloakSession for feature extraction
   * @param event intercepted AdminEvent
   * @return CompletableFuture resolving to AnomalyScoreResult
   */
  public CompletableFuture<AnomalyScoreResult> processAdminEventAsync(
      KeycloakSession session, AdminEvent event) {
    if (event == null) {
      return CompletableFuture.completedFuture(
          AnomalyScoreResult.failOpen(true, "Null admin event"));
    }

    try {
      SessionTelemetry telemetry = featureExtractor.extractFromAdminEvent(session, config, event);
      return scoringClient
          .scoreAsync(telemetry)
          .thenApply(
              result -> {
                try {
                  alertHandler.handleAlert(telemetry, result);
                } catch (Exception e) {
                  LOG.warnf("Alert handler failed for admin event: %s", e.getMessage());
                }
                return result;
              })
          .exceptionally(
              ex -> {
                LOG.warnf("Anomaly detection pipeline failed for admin event: %s", ex.getMessage());
                return AnomalyScoreResult.failOpen(telemetry.isPrivileged(), ex.getMessage());
              });
    } catch (Exception e) {
      LOG.warnf("Error during admin event feature extraction: %s", e.getMessage());
      return CompletableFuture.completedFuture(AnomalyScoreResult.failOpen(true, e.getMessage()));
    }
  }

  /** Evaluates an administrative event synchronously. */
  public AnomalyScoreResult processAdminEvent(KeycloakSession session, AdminEvent event) {
    try {
      SessionTelemetry telemetry = featureExtractor.extractFromAdminEvent(session, config, event);
      AnomalyScoreResult result = scoringClient.score(telemetry);
      if (session != null) {
        alertHandler.handleAlert(session, telemetry, result);
      } else {
        alertHandler.handleAlert(telemetry, result);
      }
      return result;
    } catch (Exception e) {
      LOG.warnf("Synchronous admin event processing failed: %s", e.getMessage());
      return AnomalyScoreResult.failOpen(true, e.getMessage());
    }
  }

  public AnomalyConfig getConfig() {
    return config;
  }

  public KeycloakSessionFeatureExtractor getFeatureExtractor() {
    return featureExtractor;
  }

  public AnomalyScoringClient getScoringClient() {
    return scoringClient;
  }

  public AnomalyAlertHandler getAlertHandler() {
    return alertHandler;
  }

  @Override
  public void close() {
    if (scoringClient != null) {
      try {
        scoringClient.close();
      } catch (Exception e) {
        LOG.warnf("Error closing scoring client: %s", e.getMessage());
      }
    }
  }
}
