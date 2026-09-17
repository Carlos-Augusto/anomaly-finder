package plugins.anomalydetector.service;

import org.jboss.logging.Logger;
import org.keycloak.models.KeycloakSession;
import org.keycloak.models.KeycloakSessionFactory;
import org.keycloak.models.RealmModel;
import org.keycloak.models.UserSessionModel;
import org.keycloak.models.utils.KeycloakModelUtils;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.SessionTelemetry;

/**
 * Handles security alert actions, MDR structured audit logging, and session note enrichment.
 *
 * <p>Supports safe off-thread session note persistence using {@link KeycloakSessionFactory}-managed
 * transactions to ensure thread safety and avoid referencing request-scoped closed sessions.
 */
public class AnomalyAlertHandler {

  private static final Logger LOG = Logger.getLogger(AnomalyAlertHandler.class);
  private static final Logger AUDIT_LOG = Logger.getLogger("SECURITY_AUDIT_ANOMALY");

  public static final String NOTE_ANOMALY_VERDICT = "ANOMALY_VERDICT";
  public static final String NOTE_RECONSTRUCTION_ERROR = "ANOMALY_RECONSTRUCTION_ERROR";
  public static final String NOTE_THRESHOLD = "ANOMALY_THRESHOLD";
  public static final String NOTE_TOP_SIGNAL = "ANOMALY_TOP_SIGNAL";
  public static final String NOTE_MODEL_GROUP = "ANOMALY_MODEL_GROUP";

  private volatile KeycloakSessionFactory sessionFactory;

  public AnomalyAlertHandler() {
    this(null);
  }

  public AnomalyAlertHandler(KeycloakSessionFactory sessionFactory) {
    this.sessionFactory = sessionFactory;
  }

  public void setSessionFactory(KeycloakSessionFactory sessionFactory) {
    this.sessionFactory = sessionFactory;
  }

  public KeycloakSessionFactory getSessionFactory() {
    return sessionFactory;
  }

  /**
   * Processes the scoring result: records security audit logs and tags session notes on a safe
   * transaction.
   *
   * @param telemetry session telemetry
   * @param result anomaly scoring verdict
   */
  public void handleAlert(SessionTelemetry telemetry, AnomalyScoreResult result) {
    if (result == null || telemetry == null) {
      return;
    }

    emitAuditLog(telemetry, result);

    // Persist session notes safely on a managed Keycloak transaction boundary
    if (sessionFactory != null && telemetry.realmId() != null && telemetry.sessionId() != null) {
      try {
        KeycloakModelUtils.runJobInTransaction(
            sessionFactory,
            session -> {
              tagSessionNotes(session, telemetry, result);
            });
      } catch (Exception e) {
        LOG.warnf("Failed to persist anomaly session notes in transaction: %s", e.getMessage());
      }
    }
  }

  /**
   * Direct invocation with an active KeycloakSession (e.g. for synchronous processing or testing).
   */
  public void handleAlert(
      KeycloakSession session, SessionTelemetry telemetry, AnomalyScoreResult result) {
    if (result == null || telemetry == null) {
      return;
    }

    emitAuditLog(telemetry, result);
    tagSessionNotes(session, telemetry, result);
  }

  private void emitAuditLog(SessionTelemetry telemetry, AnomalyScoreResult result) {
    if (result.isAnomaly()) {
      AUDIT_LOG.warnf(
          "[MDR-ANOMALY-ALERT] user_id=%s realm_id=%s session_id=%s ip=%s model_group=%s "
              + "reconstruction_error=%.6f threshold=%.6f top_signal=%s top_signal_error=%.6f "
              + "event_type=%s attribution=%s",
          telemetry.userId(),
          telemetry.realmId(),
          telemetry.sessionId(),
          telemetry.ipAddress(),
          result.modelGroup(),
          result.reconstructionError(),
          result.threshold(),
          result.topSignal(),
          result.topSignalError(),
          telemetry.eventType(),
          result.featureAttribution());

      LOG.warnf(
          "[ANOMALY-DETECTED] Behavioral anomaly detected for user '%s' in realm '%s': model_group=%s, top_signal=%s, error=%.4f (threshold=%.4f)",
          telemetry.userId(),
          telemetry.realmId(),
          result.modelGroup(),
          result.topSignal(),
          result.reconstructionError(),
          result.threshold());
    } else {
      LOG.infof(
          "[ANOMALY-EVALUATED] Session evaluated as NORMAL for user '%s' in realm '%s': model_group=%s, error=%.4f (threshold=%.4f)",
          telemetry.userId(),
          telemetry.realmId(),
          result.modelGroup(),
          result.reconstructionError(),
          result.threshold());
    }
  }

  public void tagSessionNotes(
      KeycloakSession session, SessionTelemetry telemetry, AnomalyScoreResult result) {
    if (session == null
        || telemetry == null
        || telemetry.realmId() == null
        || telemetry.sessionId() == null) {
      return;
    }

    try {
      RealmModel realm = session.realms().getRealm(telemetry.realmId());
      if (realm == null) {
        return;
      }

      UserSessionModel userSession =
          session.sessions().getUserSession(realm, telemetry.sessionId());

      if (userSession != null) {
        userSession.setNote(NOTE_ANOMALY_VERDICT, String.valueOf(result.isAnomaly()));
        userSession.setNote(
            NOTE_RECONSTRUCTION_ERROR, String.valueOf(result.reconstructionError()));
        userSession.setNote(NOTE_THRESHOLD, String.valueOf(result.threshold()));
        userSession.setNote(NOTE_TOP_SIGNAL, result.topSignal() != null ? result.topSignal() : "");
        userSession.setNote(
            NOTE_MODEL_GROUP, result.modelGroup() != null ? result.modelGroup() : "");
      }
    } catch (Exception e) {
      LOG.debugf("Could not attach anomaly notes to UserSession: %s", e.getMessage());
    }
  }
}
