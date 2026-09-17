package plugins.anomalydetector;

import java.util.Set;
import org.jboss.logging.Logger;
import org.keycloak.events.Event;
import org.keycloak.events.EventListenerProvider;
import org.keycloak.events.EventType;
import org.keycloak.events.admin.AdminEvent;
import org.keycloak.models.KeycloakSession;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.service.AnomalyDetectionService;

/**
 * Keycloak Event Listener Provider for IAM Session Anomaly Detection.
 *
 * <p>Intercepts authentication and administrative events, extracts behavioral telemetry, evaluates
 * anomaly scores via configured scoring engine (REST or embedded ONNX), and records security audit
 * trails with strict fail-open guarantees.
 */
public class AnomalyEventListenerProvider implements EventListenerProvider {

  private static final Logger LOG = Logger.getLogger(AnomalyEventListenerProvider.class);

  private static final Set<EventType> TARGET_USER_EVENTS =
      Set.of(
          EventType.LOGIN,
          EventType.LOGIN_ERROR,
          EventType.REFRESH_TOKEN,
          EventType.CODE_TO_TOKEN,
          EventType.USER_INFO_REQUEST,
          EventType.LOGOUT);

  private final KeycloakSession session;
  private final AnomalyDetectionService detectionService;

  public AnomalyEventListenerProvider(
      KeycloakSession session, AnomalyDetectionService detectionService) {
    this.session = session;
    this.detectionService = detectionService;
  }

  public AnomalyEventListenerProvider(KeycloakSession session, AnomalyConfig config) {
    this(session, new AnomalyDetectionService(config));
  }

  public KeycloakSession getSession() {
    return session;
  }

  public AnomalyDetectionService getDetectionService() {
    return detectionService;
  }

  public AnomalyConfig getConfig() {
    return detectionService != null ? detectionService.getConfig() : null;
  }

  @Override
  public void onEvent(Event event) {
    if (event == null) {
      return;
    }

    // Intercept relevant authentication and token lifecycle events
    if (event.getType() == null || TARGET_USER_EVENTS.contains(event.getType())) {
      LOG.infof(
          "Intercepted %s event for user '%s' in realm '%s' (ip=%s)",
          event.getType(), event.getUserId(), event.getRealmId(), event.getIpAddress());

      if (detectionService != null) {
        detectionService.processEventAsync(session, event);
      }
    }
  }

  @Override
  public void onEvent(AdminEvent event, boolean includeRepresentation) {
    if (event == null) {
      return;
    }

    LOG.infof(
        "Intercepted admin event: operation=%s, resourceType=%s, realm=%s, authUser=%s",
        event.getOperationType(),
        event.getResourceType(),
        event.getRealmId(),
        event.getAuthDetails() != null ? event.getAuthDetails().getUserId() : "unknown");

    if (detectionService != null) {
      detectionService.processAdminEventAsync(session, event);
    }
  }

  @Override
  public void close() {
    // Session-scoped provider cleanup; shared detectionService lifecycle is managed by Factory
  }
}
