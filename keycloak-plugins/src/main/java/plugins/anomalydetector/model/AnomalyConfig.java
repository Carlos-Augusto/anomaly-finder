package plugins.anomalydetector.model;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.Set;
import java.util.function.Function;
import org.keycloak.Config;

/**
 * Immutable configuration definition for the Anomaly Detector Keycloak SPI plugin.
 *
 * <p>Supports configuration from Keycloak subsystem config (standalone.xml / keycloak.conf),
 * environment variables, and fallback defaults.
 */
public record AnomalyConfig(
    String mode,
    String apiUrl,
    int timeoutMs,
    boolean failOpen,
    Set<String> privilegedRoles,
    String modelStandardPath,
    String modelPrivilegedPath,
    String thresholdsPath,
    String scalersPath) {

  public static final String MODE_REST = "rest";
  public static final String MODE_EMBEDDED = "embedded";

  public static final String CONF_MODE = "mode";
  public static final String CONF_API_URL = "apiUrl";
  public static final String CONF_TIMEOUT_MS = "timeoutMs";
  public static final String CONF_FAIL_OPEN = "failOpen";
  public static final String CONF_PRIVILEGED_ROLES = "privilegedRoles";
  public static final String CONF_MODEL_STANDARD_PATH = "modelStandardPath";
  public static final String CONF_MODEL_PRIVILEGED_PATH = "modelPrivilegedPath";
  public static final String CONF_THRESHOLDS_PATH = "thresholdsPath";
  public static final String CONF_SCALERS_PATH = "scalersPath";

  public static final String ENV_MODE = "ANOMALY_DETECTOR_MODE";
  public static final String ENV_API_URL = "ANOMALY_DETECTOR_API_URL";
  public static final String ENV_TIMEOUT_MS = "ANOMALY_DETECTOR_TIMEOUT_MS";
  public static final String ENV_FAIL_OPEN = "ANOMALY_DETECTOR_FAIL_OPEN";
  public static final String ENV_PRIVILEGED_ROLES = "ANOMALY_DETECTOR_PRIVILEGED_ROLES";
  public static final String ENV_MODEL_STANDARD_PATH = "ANOMALY_DETECTOR_MODEL_STANDARD_PATH";
  public static final String ENV_MODEL_PRIVILEGED_PATH = "ANOMALY_DETECTOR_MODEL_PRIVILEGED_PATH";
  public static final String ENV_THRESHOLDS_PATH = "ANOMALY_DETECTOR_THRESHOLDS_PATH";
  public static final String ENV_SCALERS_PATH = "ANOMALY_DETECTOR_SCALERS_PATH";

  public static final String DEFAULT_MODE = MODE_REST;
  public static final String DEFAULT_API_URL = "http://anomaly-finder:8000/score";
  public static final int DEFAULT_TIMEOUT_MS = 200;
  public static final boolean DEFAULT_FAIL_OPEN = true;
  public static final String DEFAULT_PRIVILEGED_ROLES_STR = "admin,realm-admin,superuser";
  public static final Set<String> DEFAULT_PRIVILEGED_ROLES =
      Collections.unmodifiableSet(
          new HashSet<>(Arrays.asList("admin", "realm-admin", "superuser")));
  public static final String DEFAULT_MODEL_STANDARD_PATH = "models/model_standard.onnx";
  public static final String DEFAULT_MODEL_PRIVILEGED_PATH = "models/model_privileged.onnx";
  public static final String DEFAULT_THRESHOLDS_PATH = "models/thresholds.json";
  public static final String DEFAULT_SCALERS_PATH = "models/scalers.json";

  public AnomalyConfig {
    privilegedRoles = Collections.unmodifiableSet(new HashSet<>(privilegedRoles));
  }

  public boolean isEmbeddedMode() {
    return MODE_EMBEDDED.equalsIgnoreCase(mode);
  }

  public boolean isRestMode() {
    return !isEmbeddedMode();
  }

  public static Builder builder() {
    return new Builder();
  }

  public static AnomalyConfig fromScope(Config.Scope scope) {
    return fromScope(scope, System::getenv);
  }

  public static AnomalyConfig fromScope(Config.Scope scope, Function<String, String> envLookup) {
    Builder builder = builder();

    String modeVal = resolveString(scope, CONF_MODE, envLookup.apply(ENV_MODE), DEFAULT_MODE);
    builder.mode(modeVal);

    String apiVal =
        resolveString(scope, CONF_API_URL, envLookup.apply(ENV_API_URL), DEFAULT_API_URL);
    builder.apiUrl(apiVal);

    int timeoutVal =
        resolveInt(scope, CONF_TIMEOUT_MS, envLookup.apply(ENV_TIMEOUT_MS), DEFAULT_TIMEOUT_MS);
    builder.timeoutMs(timeoutVal);

    boolean failOpenVal =
        resolveBoolean(scope, CONF_FAIL_OPEN, envLookup.apply(ENV_FAIL_OPEN), DEFAULT_FAIL_OPEN);
    builder.failOpen(failOpenVal);

    String privRolesVal =
        resolveString(
            scope,
            CONF_PRIVILEGED_ROLES,
            envLookup.apply(ENV_PRIVILEGED_ROLES),
            DEFAULT_PRIVILEGED_ROLES_STR);
    builder.privilegedRoles(parsePrivilegedRoles(privRolesVal));

    String stdPath =
        resolveString(
            scope,
            CONF_MODEL_STANDARD_PATH,
            envLookup.apply(ENV_MODEL_STANDARD_PATH),
            DEFAULT_MODEL_STANDARD_PATH);
    builder.modelStandardPath(stdPath);

    String privPath =
        resolveString(
            scope,
            CONF_MODEL_PRIVILEGED_PATH,
            envLookup.apply(ENV_MODEL_PRIVILEGED_PATH),
            DEFAULT_MODEL_PRIVILEGED_PATH);
    builder.modelPrivilegedPath(privPath);

    String threshPath =
        resolveString(
            scope,
            CONF_THRESHOLDS_PATH,
            envLookup.apply(ENV_THRESHOLDS_PATH),
            DEFAULT_THRESHOLDS_PATH);
    builder.thresholdsPath(threshPath);

    String scalersPath =
        resolveString(
            scope, CONF_SCALERS_PATH, envLookup.apply(ENV_SCALERS_PATH), DEFAULT_SCALERS_PATH);
    builder.scalersPath(scalersPath);

    return builder.build();
  }

  private static String resolveString(
      Config.Scope scope, String key, String envVal, String defaultVal) {
    if (scope != null && scope.get(key) != null && !scope.get(key).isBlank()) {
      return scope.get(key).trim();
    }
    if (envVal != null && !envVal.isBlank()) {
      return envVal.trim();
    }
    return defaultVal;
  }

  private static int resolveInt(Config.Scope scope, String key, String envVal, int defaultVal) {
    if (scope != null && scope.get(key) != null && !scope.get(key).isBlank()) {
      try {
        return Integer.parseInt(scope.get(key).trim());
      } catch (NumberFormatException ignored) {
        // Fall back to env or default
      }
    }
    if (envVal != null && !envVal.isBlank()) {
      try {
        return Integer.parseInt(envVal.trim());
      } catch (NumberFormatException ignored) {
        // Fall back to default
      }
    }
    return defaultVal;
  }

  private static boolean resolveBoolean(
      Config.Scope scope, String key, String envVal, boolean defaultVal) {
    if (scope != null && scope.get(key) != null && !scope.get(key).isBlank()) {
      return Boolean.parseBoolean(scope.get(key).trim());
    }
    if (envVal != null && !envVal.isBlank()) {
      return Boolean.parseBoolean(envVal.trim());
    }
    return defaultVal;
  }

  public static Set<String> parsePrivilegedRoles(String raw) {
    if (raw == null || raw.isBlank()) {
      return DEFAULT_PRIVILEGED_ROLES;
    }
    Set<String> roles = new HashSet<>();
    for (String r : raw.split(",")) {
      String trimmed = r.trim();
      if (!trimmed.isEmpty()) {
        roles.add(trimmed);
      }
    }
    return roles.isEmpty() ? DEFAULT_PRIVILEGED_ROLES : Collections.unmodifiableSet(roles);
  }

  public static class Builder {
    private String mode = DEFAULT_MODE;
    private String apiUrl = DEFAULT_API_URL;
    private int timeoutMs = DEFAULT_TIMEOUT_MS;
    private boolean failOpen = DEFAULT_FAIL_OPEN;
    private Set<String> privilegedRoles = DEFAULT_PRIVILEGED_ROLES;
    private String modelStandardPath = DEFAULT_MODEL_STANDARD_PATH;
    private String modelPrivilegedPath = DEFAULT_MODEL_PRIVILEGED_PATH;
    private String thresholdsPath = DEFAULT_THRESHOLDS_PATH;
    private String scalersPath = DEFAULT_SCALERS_PATH;

    public Builder mode(String mode) {
      if (mode != null && !mode.isBlank()) {
        this.mode = mode.trim();
      }
      return this;
    }

    public Builder apiUrl(String apiUrl) {
      if (apiUrl != null && !apiUrl.isBlank()) {
        this.apiUrl = apiUrl.trim();
      }
      return this;
    }

    public Builder timeoutMs(int timeoutMs) {
      this.timeoutMs = timeoutMs > 0 ? timeoutMs : DEFAULT_TIMEOUT_MS;
      return this;
    }

    public Builder failOpen(boolean failOpen) {
      this.failOpen = failOpen;
      return this;
    }

    public Builder privilegedRoles(Set<String> privilegedRoles) {
      if (privilegedRoles != null) {
        this.privilegedRoles = privilegedRoles;
      }
      return this;
    }

    public Builder modelStandardPath(String modelStandardPath) {
      if (modelStandardPath != null && !modelStandardPath.isBlank()) {
        this.modelStandardPath = modelStandardPath.trim();
      }
      return this;
    }

    public Builder modelPrivilegedPath(String modelPrivilegedPath) {
      if (modelPrivilegedPath != null && !modelPrivilegedPath.isBlank()) {
        this.modelPrivilegedPath = modelPrivilegedPath.trim();
      }
      return this;
    }

    public Builder thresholdsPath(String thresholdsPath) {
      if (thresholdsPath != null && !thresholdsPath.isBlank()) {
        this.thresholdsPath = thresholdsPath.trim();
      }
      return this;
    }

    public Builder scalersPath(String scalersPath) {
      if (scalersPath != null && !scalersPath.isBlank()) {
        this.scalersPath = scalersPath.trim();
      }
      return this;
    }

    public AnomalyConfig build() {
      return new AnomalyConfig(
          mode,
          apiUrl,
          timeoutMs,
          failOpen,
          privilegedRoles,
          modelStandardPath,
          modelPrivilegedPath,
          thresholdsPath,
          scalersPath);
    }
  }
}
