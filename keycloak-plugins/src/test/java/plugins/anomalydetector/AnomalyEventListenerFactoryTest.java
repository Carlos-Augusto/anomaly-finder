package plugins.anomalydetector;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.keycloak.Config;
import org.keycloak.events.EventListenerProvider;
import org.keycloak.models.KeycloakSession;
import org.keycloak.models.KeycloakSessionFactory;
import org.keycloak.provider.ProviderConfigProperty;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.SessionTelemetry;

class AnomalyEventListenerFactoryTest {

  private AnomalyEventListenerFactory factory;

  @BeforeEach
  void setUp() {
    factory = new AnomalyEventListenerFactory();
  }

  @Test
  @DisplayName("Provider ID must strictly match 'anomaly-detector'")
  void testProviderId() {
    assertThat(factory.getId()).isEqualTo("anomaly-detector");
    assertThat(AnomalyEventListenerFactory.PROVIDER_ID).isEqualTo("anomaly-detector");
  }

  @Test
  @DisplayName("Config properties metadata must expose all required configuration parameters")
  void testConfigProperties() {
    List<ProviderConfigProperty> properties = factory.getConfigProperties();
    assertThat(properties).isNotNull().isNotEmpty();

    List<String> propertyNames = properties.stream().map(ProviderConfigProperty::getName).toList();
    assertThat(propertyNames)
        .containsExactlyInAnyOrder(
            AnomalyConfig.CONF_MODE,
            AnomalyConfig.CONF_API_URL,
            AnomalyConfig.CONF_TIMEOUT_MS,
            AnomalyConfig.CONF_FAIL_OPEN,
            AnomalyConfig.CONF_PRIVILEGED_ROLES,
            AnomalyConfig.CONF_MODEL_STANDARD_PATH,
            AnomalyConfig.CONF_MODEL_PRIVILEGED_PATH,
            AnomalyConfig.CONF_THRESHOLDS_PATH,
            AnomalyConfig.CONF_SCALERS_PATH);

    ProviderConfigProperty modeProp =
        properties.stream()
            .filter(p -> p.getName().equals(AnomalyConfig.CONF_MODE))
            .findFirst()
            .orElseThrow();
    assertThat(modeProp.getOptions()).containsExactly("rest", "embedded");
    assertThat(modeProp.getDefaultValue()).isEqualTo(AnomalyConfig.DEFAULT_MODE);

    ProviderConfigProperty apiProp =
        properties.stream()
            .filter(p -> p.getName().equals(AnomalyConfig.CONF_API_URL))
            .findFirst()
            .orElseThrow();
    assertThat(apiProp.getDefaultValue()).isEqualTo("http://anomaly-finder:8000/score");
  }

  @Test
  @DisplayName("init() parses custom subsystem configurations accurately")
  void testInitWithCustomScope() {
    Config.Scope scope = mock(Config.Scope.class);
    when(scope.get(AnomalyConfig.CONF_MODE)).thenReturn("embedded");
    when(scope.get(AnomalyConfig.CONF_API_URL)).thenReturn("http://custom-host:9000/score");
    when(scope.get(AnomalyConfig.CONF_TIMEOUT_MS)).thenReturn("500");
    when(scope.get(AnomalyConfig.CONF_FAIL_OPEN)).thenReturn("false");
    when(scope.get(AnomalyConfig.CONF_PRIVILEGED_ROLES)).thenReturn("superadmin, root");
    when(scope.get(AnomalyConfig.CONF_MODEL_STANDARD_PATH)).thenReturn("/custom/std.onnx");
    when(scope.get(AnomalyConfig.CONF_MODEL_PRIVILEGED_PATH)).thenReturn("/custom/priv.onnx");
    when(scope.get(AnomalyConfig.CONF_THRESHOLDS_PATH)).thenReturn("/custom/thresh.json");
    when(scope.get(AnomalyConfig.CONF_SCALERS_PATH)).thenReturn("/custom/scalers.json");

    factory.init(scope);

    AnomalyConfig config = factory.getAnomalyConfig();
    assertThat(config).isNotNull();
    assertThat(config.mode()).isEqualTo("embedded");
    assertThat(config.isEmbeddedMode()).isTrue();
    assertThat(config.isRestMode()).isFalse();
    assertThat(config.apiUrl()).isEqualTo("http://custom-host:9000/score");
    assertThat(config.timeoutMs()).isEqualTo(500);
    assertThat(config.failOpen()).isFalse();
    assertThat(config.privilegedRoles()).containsExactlyInAnyOrder("superadmin", "root");
    assertThat(config.modelStandardPath()).isEqualTo("/custom/std.onnx");
    assertThat(config.modelPrivilegedPath()).isEqualTo("/custom/priv.onnx");
    assertThat(config.thresholdsPath()).isEqualTo("/custom/thresh.json");
    assertThat(config.scalersPath()).isEqualTo("/custom/scalers.json");
  }

  @Test
  @DisplayName("init() falls back to standard defaults when scope is empty")
  void testInitWithDefaults() {
    Config.Scope scope = mock(Config.Scope.class);
    factory.init(scope);

    AnomalyConfig config = factory.getAnomalyConfig();
    assertThat(config).isNotNull();
    assertThat(config.mode()).isEqualTo("rest");
    assertThat(config.isRestMode()).isTrue();
    assertThat(config.isEmbeddedMode()).isFalse();
    assertThat(config.apiUrl()).isEqualTo("http://anomaly-finder:8000/score");
    assertThat(config.timeoutMs()).isEqualTo(200);
    assertThat(config.failOpen()).isTrue();
    assertThat(config.privilegedRoles())
        .containsExactlyInAnyOrder("admin", "realm-admin", "superuser");
    assertThat(config.scalersPath()).isEqualTo("models/scalers.json");
  }

  @Test
  @DisplayName(
      "create() returns initialized AnomalyEventListenerProvider with current session and config")
  void testCreateProvider() {
    KeycloakSession session = mock(KeycloakSession.class);
    KeycloakSessionFactory sessionFactory = mock(KeycloakSessionFactory.class);
    factory.init(null);
    factory.postInit(sessionFactory);

    EventListenerProvider provider = factory.create(session);
    assertThat(provider).isInstanceOf(AnomalyEventListenerProvider.class);

    AnomalyEventListenerProvider anomalyProvider = (AnomalyEventListenerProvider) provider;
    assertThat(anomalyProvider.getSession()).isSameAs(session);
    assertThat(anomalyProvider.getConfig()).isEqualTo(factory.getAnomalyConfig());

    // Verify safe close and no exceptions on dummy events
    anomalyProvider.onEvent((org.keycloak.events.Event) null);
    anomalyProvider.onEvent((org.keycloak.events.admin.AdminEvent) null, false);
    anomalyProvider.close();
    factory.close();
  }

  @Test
  @DisplayName("SessionTelemetry record accurately encapsulates raw Tier-1 telemetry")
  void testSessionTelemetryModel() {
    SessionTelemetry telemetry =
        SessionTelemetry.builder()
            .hour(14.5)
            .dayOfWeek(3.0)
            .geoDistance(25.0)
            .sessionDuration(1800.0)
            .resourceAccessCount(5.0)
            .failedLoginCount(1.0)
            .dataTransferMb(12.3)
            .concurrentSessions(2.0)
            .actionCount(10.0)
            .isPrivileged(true)
            .userId("user-123")
            .realmId("master")
            .sessionId("session-abc")
            .ipAddress("192.168.1.100")
            .eventType("LOGIN")
            .build();

    assertThat(telemetry.hour()).isEqualTo(14.5);
    assertThat(telemetry.dayOfWeek()).isEqualTo(3.0);
    assertThat(telemetry.geoDistance()).isEqualTo(25.0);
    assertThat(telemetry.sessionDuration()).isEqualTo(1800.0);
    assertThat(telemetry.resourceAccessCount()).isEqualTo(5.0);
    assertThat(telemetry.failedLoginCount()).isEqualTo(1.0);
    assertThat(telemetry.dataTransferMb()).isEqualTo(12.3);
    assertThat(telemetry.concurrentSessions()).isEqualTo(2.0);
    assertThat(telemetry.actionCount()).isEqualTo(10.0);
    assertThat(telemetry.isPrivileged()).isTrue();
    assertThat(telemetry.userId()).isEqualTo("user-123");
    assertThat(telemetry.realmId()).isEqualTo("master");
    assertThat(telemetry.sessionId()).isEqualTo("session-abc");
    assertThat(telemetry.ipAddress()).isEqualTo("192.168.1.100");
    assertThat(telemetry.eventType()).isEqualTo("LOGIN");
  }

  @Test
  @DisplayName("AnomalyScoreResult correctly represents verdicts and fail-open state")
  void testAnomalyScoreResultModel() {
    Map<String, Double> attributions = new HashMap<>();
    attributions.put("session_duration", 0.045);
    attributions.put("log_geo_distance", 0.120);

    AnomalyScoreResult result =
        AnomalyScoreResult.builder()
            .isAnomaly(true)
            .reconstructionError(0.65)
            .threshold(0.48)
            .isPrivileged(false)
            .modelGroup("standard")
            .topSignal("log_geo_distance")
            .topSignalError(0.120)
            .featureAttribution(attributions)
            .build();

    assertThat(result.isAnomaly()).isTrue();
    assertThat(result.reconstructionError()).isEqualTo(0.65);
    assertThat(result.threshold()).isEqualTo(0.48);
    assertThat(result.isPrivileged()).isFalse();
    assertThat(result.modelGroup()).isEqualTo("standard");
    assertThat(result.topSignal()).isEqualTo("log_geo_distance");
    assertThat(result.topSignalError()).isEqualTo(0.120);
    assertThat(result.featureAttribution()).containsEntry("log_geo_distance", 0.120);

    AnomalyScoreResult failOpenResult = AnomalyScoreResult.failOpen(true, "timeout 200ms");
    assertThat(failOpenResult.isAnomaly()).isFalse();
    assertThat(failOpenResult.isPrivileged()).isTrue();
    assertThat(failOpenResult.modelGroup()).isEqualTo("privileged");
    assertThat(failOpenResult.topSignal()).contains("fail-open: timeout 200ms");
  }
}
