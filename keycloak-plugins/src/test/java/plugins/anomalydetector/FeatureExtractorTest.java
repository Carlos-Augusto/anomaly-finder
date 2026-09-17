package plugins.anomalydetector;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;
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
import org.keycloak.models.RealmModel;
import org.keycloak.models.RealmProvider;
import org.keycloak.models.RoleModel;
import org.keycloak.models.UserLoginFailureModel;
import org.keycloak.models.UserLoginFailureProvider;
import org.keycloak.models.UserModel;
import org.keycloak.models.UserProvider;
import org.keycloak.models.UserSessionModel;
import org.keycloak.models.UserSessionProvider;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.SessionTelemetry;
import plugins.anomalydetector.service.KeycloakSessionFeatureExtractor;

class FeatureExtractorTest {

  private KeycloakSessionFeatureExtractor extractor;
  private AnomalyConfig config;

  @BeforeEach
  void setUp() {
    extractor = new KeycloakSessionFeatureExtractor();
    config =
        AnomalyConfig.builder()
            .privilegedRoles(Set.of("admin", "realm-admin", "superuser"))
            .build();
  }

  @Test
  @DisplayName(
      "Should engineer exact 11-dimensional feature vector with cyclic trigonometric accuracy")
  void testEngineerFeaturesCyclicAccuracy() {
    // Midnight (hour=0), Monday (day=0), 0km distance
    SessionTelemetry t1 =
        SessionTelemetry.builder()
            .hour(0.0)
            .dayOfWeek(0.0)
            .geoDistance(0.0)
            .sessionDuration(120.0)
            .resourceAccessCount(5.0)
            .failedLoginCount(0.0)
            .dataTransferMb(1.5)
            .concurrentSessions(1.0)
            .actionCount(8.0)
            .isPrivileged(false)
            .build();

    float[] v1 = KeycloakSessionFeatureExtractor.engineerFeatures(t1);
    assertThat(v1).hasSize(11);
    // sin(0)=0, cos(0)=1
    assertThat(v1[0]).isCloseTo(0.0f, within(1e-5f));
    assertThat(v1[1]).isCloseTo(1.0f, within(1e-5f));
    // sin(0)=0, cos(0)=1
    assertThat(v1[2]).isCloseTo(0.0f, within(1e-5f));
    assertThat(v1[3]).isCloseTo(1.0f, within(1e-5f));
    // log1p(0)=0
    assertThat(v1[4]).isCloseTo(0.0f, within(1e-5f));
    assertThat(v1[5]).isEqualTo(120.0f);
    assertThat(v1[6]).isEqualTo(5.0f);
    assertThat(v1[7]).isEqualTo(0.0f);
    assertThat(v1[8]).isEqualTo(1.5f);
    assertThat(v1[9]).isEqualTo(1.0f);
    assertThat(v1[10]).isEqualTo(8.0f);

    // 6:00 AM (hour=6), day=1.75 (Thursday quarter-day), 100km distance
    SessionTelemetry t2 =
        SessionTelemetry.builder()
            .hour(6.0)
            .dayOfWeek(1.75)
            .geoDistance(100.0)
            .sessionDuration(300.0)
            .resourceAccessCount(12.0)
            .failedLoginCount(3.0)
            .dataTransferMb(45.0)
            .concurrentSessions(2.0)
            .actionCount(20.0)
            .isPrivileged(true)
            .build();

    float[] v2 = KeycloakSessionFeatureExtractor.engineerFeatures(t2);
    // sin(2*PI*6/24)=sin(PI/2)=1, cos(2*PI*6/24)=cos(PI/2)=0
    assertThat(v2[0]).isCloseTo(1.0f, within(1e-5f));
    assertThat(v2[1]).isCloseTo(0.0f, within(1e-5f));
    // sin(2*PI*1.75/7)=sin(PI/2)=1, cos(2*PI*1.75/7)=0
    assertThat(v2[2]).isCloseTo(1.0f, within(1e-5f));
    assertThat(v2[3]).isCloseTo(0.0f, within(1e-5f));
    // log1p(100) = ln(101) ~ 4.6151205
    assertThat(v2[4]).isCloseTo((float) Math.log(101.0), within(1e-5f));
  }

  @Test
  @DisplayName("Should enforce non-negative boundaries and safe minimums")
  void testBoundarySafeguards() {
    SessionTelemetry t =
        SessionTelemetry.builder()
            .hour(-5.0)
            .dayOfWeek(-1.0)
            .geoDistance(-50.0)
            .sessionDuration(-10.0)
            .resourceAccessCount(-2.0)
            .failedLoginCount(-1.0)
            .dataTransferMb(-100.0)
            .concurrentSessions(0.0) // Must floor to 1.0
            .actionCount(-5.0)
            .isPrivileged(false)
            .build();

    float[] v = KeycloakSessionFeatureExtractor.engineerFeatures(t);
    assertThat(v[4]).isEqualTo(0.0f); // log1p(0)
    assertThat(v[5]).isEqualTo(0.0f);
    assertThat(v[6]).isEqualTo(0.0f);
    assertThat(v[7]).isEqualTo(0.0f);
    assertThat(v[8]).isEqualTo(0.0f);
    assertThat(v[9]).isEqualTo(1.0f); // concurrent sessions floored to 1.0
    assertThat(v[10]).isEqualTo(0.0f);
  }

  @Test
  @DisplayName("Should detect privileged users by realm roles correctly")
  void testIsUserPrivileged() {
    UserModel regularUser = mock(UserModel.class);
    RoleModel userRole = mock(RoleModel.class);
    when(userRole.getName()).thenReturn("default-roles-master");
    when(regularUser.getRealmRoleMappingsStream()).thenReturn(Stream.of(userRole));

    UserModel adminUser = mock(UserModel.class);
    RoleModel adminRole = mock(RoleModel.class);
    when(adminRole.getName()).thenReturn("realm-admin");
    when(adminUser.getRealmRoleMappingsStream()).thenReturn(Stream.of(userRole, adminRole));

    Set<String> privRoles = Set.of("admin", "realm-admin", "superuser");

    assertThat(KeycloakSessionFeatureExtractor.isUserPrivileged(regularUser, privRoles)).isFalse();
    assertThat(KeycloakSessionFeatureExtractor.isUserPrivileged(adminUser, privRoles)).isTrue();
    assertThat(KeycloakSessionFeatureExtractor.isUserPrivileged(null, privRoles)).isFalse();
    assertThat(KeycloakSessionFeatureExtractor.isUserPrivileged(adminUser, Collections.emptySet()))
        .isFalse();
  }

  @Test
  @DisplayName("Should extract complete telemetry from Keycloak user login Event")
  void testExtractFromEvent() {
    KeycloakSession session = mock(KeycloakSession.class);
    RealmProvider realmProvider = mock(RealmProvider.class);
    UserProvider userProvider = mock(UserProvider.class);
    UserSessionProvider sessionProvider = mock(UserSessionProvider.class);
    UserLoginFailureProvider loginFailureProvider = mock(UserLoginFailureProvider.class);
    RealmModel realm = mock(RealmModel.class);
    UserModel user = mock(UserModel.class);
    UserLoginFailureModel failureModel = mock(UserLoginFailureModel.class);

    when(session.realms()).thenReturn(realmProvider);
    when(session.users()).thenReturn(userProvider);
    when(session.sessions()).thenReturn(sessionProvider);
    when(session.loginFailures()).thenReturn(loginFailureProvider);
    when(realmProvider.getRealm("test-realm")).thenReturn(realm);
    when(userProvider.getUserById(realm, "user-123")).thenReturn(user);
    when(user.getId()).thenReturn("user-123");

    RoleModel userRole = mock(RoleModel.class);
    when(userRole.getName()).thenReturn("standard-user");
    when(user.getRealmRoleMappingsStream()).thenReturn(Stream.of(userRole));

    UserSessionModel s1 = mock(UserSessionModel.class);
    UserSessionModel s2 = mock(UserSessionModel.class);
    when(sessionProvider.getUserSessionsStream(realm, user)).thenReturn(Stream.of(s1, s2));

    when(loginFailureProvider.getUserLoginFailure(realm, "user-123")).thenReturn(failureModel);
    when(failureModel.getNumFailures()).thenReturn(4);

    Event event = new Event();
    event.setId("evt-001");
    event.setType(EventType.LOGIN);
    event.setRealmId("test-realm");
    event.setUserId("user-123");
    event.setSessionId("sess-abc");
    event.setIpAddress("192.168.1.100");

    // 2026-09-17T14:30:00Z -> Thursday (weekday=3), Hour=14.5
    long epochMillis =
        ZonedDateTime.of(2026, 9, 17, 14, 30, 0, 0, ZoneOffset.UTC).toInstant().toEpochMilli();
    event.setTime(epochMillis);

    Map<String, String> details = new HashMap<>();
    details.put("geo_distance", "25.4");
    details.put("session_duration", "1800");
    details.put("resource_access_count", "10");
    details.put("data_transfer_mb", "12.8");
    details.put("action_count", "15");
    event.setDetails(details);

    SessionTelemetry telemetry = extractor.extractFromEvent(session, config, event);

    assertThat(telemetry.userId()).isEqualTo("user-123");
    assertThat(telemetry.realmId()).isEqualTo("test-realm");
    assertThat(telemetry.sessionId()).isEqualTo("sess-abc");
    assertThat(telemetry.ipAddress()).isEqualTo("192.168.1.100");
    assertThat(telemetry.eventType()).isEqualTo("LOGIN");
    assertThat(telemetry.hour()).isCloseTo(14.5, within(0.01));
    assertThat(telemetry.dayOfWeek()).isEqualTo(3.0); // Thursday = 3
    assertThat(telemetry.geoDistance()).isEqualTo(25.4);
    assertThat(telemetry.sessionDuration()).isEqualTo(1800.0);
    assertThat(telemetry.resourceAccessCount()).isEqualTo(10.0);
    assertThat(telemetry.failedLoginCount()).isEqualTo(4.0);
    assertThat(telemetry.dataTransferMb()).isEqualTo(12.8);
    assertThat(telemetry.concurrentSessions()).isEqualTo(2.0);
    assertThat(telemetry.actionCount()).isEqualTo(15.0);
    assertThat(telemetry.isPrivileged()).isFalse();
  }

  @Test
  @DisplayName("Should extract telemetry from Keycloak AdminEvent")
  void testExtractFromAdminEvent() {
    KeycloakSession session = mock(KeycloakSession.class);
    AdminEvent adminEvent = new AdminEvent();
    adminEvent.setId("adm-001");
    adminEvent.setOperationType(OperationType.CREATE);
    adminEvent.setResourceType(ResourceType.USER);
    adminEvent.setRealmId("master");

    AuthDetails authDetails = new AuthDetails();
    authDetails.setUserId("admin-uuid");
    authDetails.setIpAddress("10.0.0.1");
    adminEvent.setAuthDetails(authDetails);

    long epochMillis =
        ZonedDateTime.of(2026, 9, 17, 10, 0, 0, 0, ZoneOffset.UTC).toInstant().toEpochMilli();
    adminEvent.setTime(epochMillis);

    SessionTelemetry telemetry = extractor.extractFromAdminEvent(session, config, adminEvent);

    assertThat(telemetry.userId()).isEqualTo("admin-uuid");
    assertThat(telemetry.realmId()).isEqualTo("master");
    assertThat(telemetry.ipAddress()).isEqualTo("10.0.0.1");
    assertThat(telemetry.isPrivileged()).isTrue();
    assertThat(telemetry.eventType()).isEqualTo("CREATE");
    assertThat(telemetry.hour()).isCloseTo(10.0, within(0.01));
    assertThat(telemetry.dayOfWeek()).isEqualTo(3.0);
  }
}
