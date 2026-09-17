package plugins.anomalydetector;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import org.jboss.logging.Logger;
import org.keycloak.Config;
import org.keycloak.events.EventListenerProvider;
import org.keycloak.events.EventListenerProviderFactory;
import org.keycloak.models.KeycloakSession;
import org.keycloak.models.KeycloakSessionFactory;
import org.keycloak.provider.ProviderConfigProperty;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.service.AnomalyDetectionService;

/**
 * Factory for creating {@link AnomalyEventListenerProvider} instances.
 *
 * <p>Registers the SPI provider ID "anomaly-detector", declares Admin Console configuration
 * metadata, and manages the lifecycle of singleton resources across the Keycloak JVM runtime.
 */
public class AnomalyEventListenerFactory implements EventListenerProviderFactory {

  public static final String PROVIDER_ID = "anomaly-detector";
  private static final Logger LOG = Logger.getLogger(AnomalyEventListenerFactory.class);

  private static final List<ProviderConfigProperty> CONFIG_PROPERTIES;

  static {
    List<ProviderConfigProperty> properties = new ArrayList<>();

    ProviderConfigProperty modeProp = new ProviderConfigProperty();
    modeProp.setName(AnomalyConfig.CONF_MODE);
    modeProp.setLabel("Inference Mode");
    modeProp.setHelpText(
        "Execution mode for scoring sessions: 'rest' (FastAPI microservice) or 'embedded' (in-process ONNX Runtime).");
    modeProp.setType(ProviderConfigProperty.LIST_TYPE);
    modeProp.setOptions(Arrays.asList(AnomalyConfig.MODE_REST, AnomalyConfig.MODE_EMBEDDED));
    modeProp.setDefaultValue(AnomalyConfig.DEFAULT_MODE);
    properties.add(modeProp);

    ProviderConfigProperty apiUrlProp = new ProviderConfigProperty();
    apiUrlProp.setName(AnomalyConfig.CONF_API_URL);
    apiUrlProp.setLabel("FastAPI Prediction Endpoint URL");
    apiUrlProp.setHelpText("Full REST endpoint URL for scoring when mode is set to 'rest'.");
    apiUrlProp.setType(ProviderConfigProperty.STRING_TYPE);
    apiUrlProp.setDefaultValue(AnomalyConfig.DEFAULT_API_URL);
    properties.add(apiUrlProp);

    ProviderConfigProperty timeoutProp = new ProviderConfigProperty();
    timeoutProp.setName(AnomalyConfig.CONF_TIMEOUT_MS);
    timeoutProp.setLabel("REST Socket Timeout (ms)");
    timeoutProp.setHelpText(
        "Maximum time in milliseconds to wait for a REST scoring response before tripping fail-open.");
    timeoutProp.setType(ProviderConfigProperty.STRING_TYPE);
    timeoutProp.setDefaultValue(String.valueOf(AnomalyConfig.DEFAULT_TIMEOUT_MS));
    properties.add(timeoutProp);

    ProviderConfigProperty failOpenProp = new ProviderConfigProperty();
    failOpenProp.setName(AnomalyConfig.CONF_FAIL_OPEN);
    failOpenProp.setLabel("Fail-Open Resilience");
    failOpenProp.setHelpText(
        "When true, transient scoring timeouts or network outages will not disrupt authentication.");
    failOpenProp.setType(ProviderConfigProperty.BOOLEAN_TYPE);
    failOpenProp.setDefaultValue(String.valueOf(AnomalyConfig.DEFAULT_FAIL_OPEN));
    properties.add(failOpenProp);

    ProviderConfigProperty privRolesProp = new ProviderConfigProperty();
    privRolesProp.setName(AnomalyConfig.CONF_PRIVILEGED_ROLES);
    privRolesProp.setLabel("Privileged Role Names");
    privRolesProp.setHelpText(
        "Comma-separated list of realm roles designating privileged accounts for model segregation.");
    privRolesProp.setType(ProviderConfigProperty.STRING_TYPE);
    privRolesProp.setDefaultValue(AnomalyConfig.DEFAULT_PRIVILEGED_ROLES_STR);
    properties.add(privRolesProp);

    ProviderConfigProperty modelStdProp = new ProviderConfigProperty();
    modelStdProp.setName(AnomalyConfig.CONF_MODEL_STANDARD_PATH);
    modelStdProp.setLabel("Standard ONNX Model Path");
    modelStdProp.setHelpText("File path to the standard autoencoder ONNX model artifact.");
    modelStdProp.setType(ProviderConfigProperty.STRING_TYPE);
    modelStdProp.setDefaultValue(AnomalyConfig.DEFAULT_MODEL_STANDARD_PATH);
    properties.add(modelStdProp);

    ProviderConfigProperty modelPrivProp = new ProviderConfigProperty();
    modelPrivProp.setName(AnomalyConfig.CONF_MODEL_PRIVILEGED_PATH);
    modelPrivProp.setLabel("Privileged ONNX Model Path");
    modelPrivProp.setHelpText("File path to the privileged autoencoder ONNX model artifact.");
    modelPrivProp.setType(ProviderConfigProperty.STRING_TYPE);
    modelPrivProp.setDefaultValue(AnomalyConfig.DEFAULT_MODEL_PRIVILEGED_PATH);
    properties.add(modelPrivProp);

    ProviderConfigProperty threshProp = new ProviderConfigProperty();
    threshProp.setName(AnomalyConfig.CONF_THRESHOLDS_PATH);
    threshProp.setLabel("Thresholds Configuration Path");
    threshProp.setHelpText("File path to the thresholds.json configuration file.");
    threshProp.setType(ProviderConfigProperty.STRING_TYPE);
    threshProp.setDefaultValue(AnomalyConfig.DEFAULT_THRESHOLDS_PATH);
    properties.add(threshProp);

    ProviderConfigProperty scalersProp = new ProviderConfigProperty();
    scalersProp.setName(AnomalyConfig.CONF_SCALERS_PATH);
    scalersProp.setLabel("Scalers Configuration Path");
    scalersProp.setHelpText("File path to the scalers.json configuration file.");
    scalersProp.setType(ProviderConfigProperty.STRING_TYPE);
    scalersProp.setDefaultValue(AnomalyConfig.DEFAULT_SCALERS_PATH);
    properties.add(scalersProp);

    CONFIG_PROPERTIES = Collections.unmodifiableList(properties);
  }

  private AnomalyConfig anomalyConfig;
  private AnomalyDetectionService detectionService;

  @Override
  public String getId() {
    return PROVIDER_ID;
  }

  public List<ProviderConfigProperty> getConfigProperties() {
    return CONFIG_PROPERTIES;
  }

  public AnomalyConfig getAnomalyConfig() {
    return anomalyConfig;
  }

  public AnomalyDetectionService getDetectionService() {
    return detectionService;
  }

  @Override
  public EventListenerProvider create(KeycloakSession session) {
    return new AnomalyEventListenerProvider(session, detectionService);
  }

  @Override
  public void init(Config.Scope config) {
    this.anomalyConfig = AnomalyConfig.fromScope(config);
    this.detectionService = new AnomalyDetectionService(anomalyConfig);
    LOG.infof(
        "Initialized AnomalyEventListenerFactory [providerId=%s, mode=%s, apiUrl=%s, timeoutMs=%d, failOpen=%b, privilegedRoles=%s]",
        PROVIDER_ID,
        anomalyConfig.mode(),
        anomalyConfig.apiUrl(),
        anomalyConfig.timeoutMs(),
        anomalyConfig.failOpen(),
        anomalyConfig.privilegedRoles());
  }

  @Override
  public void postInit(KeycloakSessionFactory factory) {
    if (detectionService != null && factory != null) {
      detectionService.setSessionFactory(factory);
    }
    LOG.debugf("AnomalyEventListenerFactory postInit complete for factory: %s", factory);
  }

  @Override
  public void close() {
    if (detectionService != null) {
      detectionService.close();
    }
    LOG.infof("Closed AnomalyEventListenerFactory [providerId=%s]", PROVIDER_ID);
  }
}
