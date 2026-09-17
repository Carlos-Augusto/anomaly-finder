package plugins.anomalydetector;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.Collections;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.keycloak.events.Event;
import org.keycloak.events.EventType;
import org.keycloak.events.admin.AdminEvent;
import org.keycloak.events.admin.AuthDetails;
import org.keycloak.events.admin.OperationType;
import org.keycloak.events.admin.ResourceType;
import org.keycloak.models.KeycloakSession;
import org.keycloak.models.KeycloakSessionFactory;
import org.keycloak.models.KeycloakTransactionManager;
import org.keycloak.models.RealmModel;
import org.keycloak.models.RealmProvider;
import org.keycloak.models.UserSessionModel;
import org.keycloak.models.UserSessionProvider;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.SessionTelemetry;
import plugins.anomalydetector.service.AnomalyAlertHandler;
import plugins.anomalydetector.service.AnomalyDetectionService;
import plugins.anomalydetector.service.AnomalyScoringClient;
import plugins.anomalydetector.service.KeycloakSessionFeatureExtractor;

class AnomalyEventListenerProviderTest {

  private KeycloakSession session;
  private KeycloakSession backgroundSession;
  private KeycloakSessionFactory sessionFactory;
  private KeycloakTransactionManager txManager;
  private RealmProvider realmProvider;
  private UserSessionProvider sessionProvider;
  private RealmModel realm;
  private UserSessionModel userSession;
  private AnomalyScoringClient scoringClient;
  private AnomalyAlertHandler alertHandler;
  private AnomalyDetectionService detectionService;
  private AnomalyEventListenerProvider provider;
  private AnomalyConfig config;

  @BeforeEach
  void setUp() {
    session = mock(KeycloakSession.class);
    backgroundSession = mock(KeycloakSession.class);
    sessionFactory = mock(KeycloakSessionFactory.class);
    txManager = mock(KeycloakTransactionManager.class);
    realmProvider = mock(RealmProvider.class);
    sessionProvider = mock(UserSessionProvider.class);
    realm = mock(RealmModel.class);
    userSession = mock(UserSessionModel.class);
    scoringClient = mock(AnomalyScoringClient.class);

    when(session.realms()).thenReturn(realmProvider);
    when(session.sessions()).thenReturn(sessionProvider);
    when(backgroundSession.realms()).thenReturn(realmProvider);
    when(backgroundSession.sessions()).thenReturn(sessionProvider);
    when(backgroundSession.getTransactionManager()).thenReturn(txManager);
    when(sessionFactory.create()).thenReturn(backgroundSession);

    when(realmProvider.getRealm("test-realm")).thenReturn(realm);
    when(sessionProvider.getUserSession(realm, "sess-123")).thenReturn(userSession);

    config = AnomalyConfig.builder().build();
    alertHandler = new AnomalyAlertHandler(sessionFactory);
    detectionService =
        new AnomalyDetectionService(
            config, new KeycloakSessionFeatureExtractor(), scoringClient, alertHandler);
    provider = new AnomalyEventListenerProvider(session, detectionService);
  }

  @Test
  @DisplayName(
      "Should intercept LOGIN event and process async scoring with safe session note tagging")
  void testOnEventLoginScoredNormal() {
    Event event = new Event();
    event.setId("evt-1");
    event.setType(EventType.LOGIN);
    event.setRealmId("test-realm");
    event.setUserId("user-1");
    event.setSessionId("sess-123");
    event.setTime(System.currentTimeMillis());

    AnomalyScoreResult normalScore =
        AnomalyScoreResult.builder()
            .isAnomaly(false)
            .reconstructionError(0.12)
            .threshold(0.50)
            .isPrivileged(false)
            .topSignal("session_duration")
            .topSignalError(0.03)
            .featureAttribution(Map.of("session_duration", 0.03))
            .build();

    when(scoringClient.scoreAsync(any(SessionTelemetry.class)))
        .thenReturn(CompletableFuture.completedFuture(normalScore));

    provider.onEvent(event);

    verify(scoringClient).scoreAsync(any(SessionTelemetry.class));
    verify(sessionFactory).create();
    verify(userSession).setNote(AnomalyAlertHandler.NOTE_ANOMALY_VERDICT, "false");
    verify(userSession).setNote(AnomalyAlertHandler.NOTE_RECONSTRUCTION_ERROR, "0.12");
    verify(userSession).setNote(AnomalyAlertHandler.NOTE_THRESHOLD, "0.5");
    verify(userSession).setNote(AnomalyAlertHandler.NOTE_TOP_SIGNAL, "session_duration");
  }

  @Test
  @DisplayName("Should flag anomaly and record security alert on suspicious event")
  void testOnEventAnomalyDetected() {
    Event event = new Event();
    event.setId("evt-anom");
    event.setType(EventType.LOGIN);
    event.setRealmId("test-realm");
    event.setUserId("attacker");
    event.setSessionId("sess-123");
    event.setIpAddress("198.51.100.1");
    event.setTime(System.currentTimeMillis());

    AnomalyScoreResult anomalyScore =
        AnomalyScoreResult.builder()
            .isAnomaly(true)
            .reconstructionError(3.45)
            .threshold(0.50)
            .isPrivileged(false)
            .topSignal("log_geo_distance")
            .topSignalError(2.89)
            .featureAttribution(Map.of("log_geo_distance", 2.89, "failed_login_count", 0.56))
            .build();

    when(scoringClient.scoreAsync(any(SessionTelemetry.class)))
        .thenReturn(CompletableFuture.completedFuture(anomalyScore));

    provider.onEvent(event);

    verify(scoringClient).scoreAsync(any(SessionTelemetry.class));
    verify(sessionFactory).create();
    verify(userSession).setNote(AnomalyAlertHandler.NOTE_ANOMALY_VERDICT, "true");
    verify(userSession).setNote(AnomalyAlertHandler.NOTE_RECONSTRUCTION_ERROR, "3.45");
    verify(userSession).setNote(AnomalyAlertHandler.NOTE_TOP_SIGNAL, "log_geo_distance");
  }

  @Test
  @DisplayName("Should preserve fail-open semantics when scoring client fails")
  void testFailOpenResilience() {
    Event event = new Event();
    event.setId("evt-fail");
    event.setType(EventType.LOGIN);
    event.setRealmId("test-realm");
    event.setUserId("user-2");
    event.setSessionId("sess-123");
    event.setTime(System.currentTimeMillis());

    CompletableFuture<AnomalyScoreResult> failedFuture = new CompletableFuture<>();
    failedFuture.completeExceptionally(new RuntimeException("Connection timeout"));
    when(scoringClient.scoreAsync(any(SessionTelemetry.class))).thenReturn(failedFuture);

    // Event listener must not throw exception
    provider.onEvent(event);

    verify(scoringClient).scoreAsync(any(SessionTelemetry.class));
  }

  @Test
  @DisplayName("Should intercept AdminEvent and evaluate privileged anomaly telemetry")
  void testOnAdminEvent() {
    AdminEvent adminEvent = new AdminEvent();
    adminEvent.setId("adm-10");
    adminEvent.setOperationType(OperationType.UPDATE);
    adminEvent.setResourceType(ResourceType.REALM);
    adminEvent.setRealmId("test-realm");

    AuthDetails auth = new AuthDetails();
    auth.setUserId("admin-1");
    auth.setIpAddress("10.0.0.5");
    adminEvent.setAuthDetails(auth);
    adminEvent.setTime(System.currentTimeMillis());

    AnomalyScoreResult adminScore =
        AnomalyScoreResult.builder()
            .isAnomaly(false)
            .reconstructionError(0.20)
            .threshold(0.60)
            .isPrivileged(true)
            .topSignal("action_count")
            .topSignalError(0.05)
            .featureAttribution(Collections.emptyMap())
            .build();

    when(scoringClient.scoreAsync(any(SessionTelemetry.class)))
        .thenReturn(CompletableFuture.completedFuture(adminScore));

    provider.onEvent(adminEvent, false);

    verify(scoringClient).scoreAsync(any(SessionTelemetry.class));
  }

  @Test
  @DisplayName("Should ignore null events gracefully")
  void testNullEventsHandled() {
    provider.onEvent((Event) null);
    provider.onEvent((AdminEvent) null, false);

    verify(scoringClient, never()).scoreAsync(any());
  }
}
