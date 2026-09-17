package plugins.anomalydetector.service;

import java.time.Instant;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.jboss.logging.Logger;
import org.keycloak.events.Event;
import org.keycloak.events.admin.AdminEvent;
import org.keycloak.models.KeycloakSession;
import org.keycloak.models.RealmModel;
import org.keycloak.models.RoleModel;
import org.keycloak.models.UserLoginFailureModel;
import org.keycloak.models.UserModel;
import org.keycloak.models.UserSessionProvider;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.SessionTelemetry;

/**
 * Extracts and engineers behavioral session features from Keycloak events and session contexts.
 *
 * <p>Strictly implements the 11-dimensional engineered feature vector defined in
 * ADR-010-Feature-Definitions.md and src/preprocess.py:
 *
 * <ul>
 *   <li>Cyclic Hour: sin_hour, cos_hour (period = 24.0)
 *   <li>Cyclic Day: sin_day, cos_day (period = 7.0, Monday=0 .. Sunday=6)
 *   <li>Log Geo Distance: ln(1 + max(0, geo_distance))
 *   <li>Continuous Behavioral Metrics: session_duration, resource_access_count, failed_login_count,
 *       data_transfer_mb, concurrent_sessions, action_count
 *   <li>Privileged Account Classification: inspection of realm and client role mappings
 * </ul>
 */
public class KeycloakSessionFeatureExtractor {

  private static final Logger LOG = Logger.getLogger(KeycloakSessionFeatureExtractor.class);

  public static final double HOUR_PERIOD = 24.0;
  public static final double DAY_PERIOD = 7.0;

  public static final List<String> ENGINEERED_FEATURE_NAMES =
      List.of(
          "sin_hour",
          "cos_hour",
          "sin_day",
          "cos_day",
          "log_geo_distance",
          "session_duration",
          "resource_access_count",
          "failed_login_count",
          "data_transfer_mb",
          "concurrent_sessions",
          "action_count");

  public static final int FEATURE_DIMENSION = 11;

  /**
   * Transforms raw session telemetry into the 11-dimensional engineered float vector.
   *
   * @param telemetry raw session telemetry
   * @return 11-dimensional float array
   */
  public static float[] engineerFeatures(SessionTelemetry telemetry) {
    if (telemetry == null) {
      return new float[FEATURE_DIMENSION];
    }

    float[] vector = new float[FEATURE_DIMENSION];

    // 1. Cyclic hour encoding (period = 24.0)
    double hour = telemetry.hour();
    vector[0] = (float) Math.sin(2.0 * Math.PI * hour / HOUR_PERIOD);
    vector[1] = (float) Math.cos(2.0 * Math.PI * hour / HOUR_PERIOD);

    // 2. Cyclic day encoding (period = 7.0)
    double day = telemetry.dayOfWeek();
    vector[2] = (float) Math.sin(2.0 * Math.PI * day / DAY_PERIOD);
    vector[3] = (float) Math.cos(2.0 * Math.PI * day / DAY_PERIOD);

    // 3. Log-transformed geo distance (ln(1 + max(0, geo_distance)))
    double geoDist = Math.max(0.0, telemetry.geoDistance());
    vector[4] = (float) Math.log1p(geoDist);

    // 4. Raw continuous behavioral metrics
    vector[5] = (float) Math.max(0.0, telemetry.sessionDuration());
    vector[6] = (float) Math.max(0.0, telemetry.resourceAccessCount());
    vector[7] = (float) Math.max(0.0, telemetry.failedLoginCount());
    vector[8] = (float) Math.max(0.0, telemetry.dataTransferMb());
    vector[9] = (float) Math.max(1.0, telemetry.concurrentSessions());
    vector[10] = (float) Math.max(0.0, telemetry.actionCount());

    return vector;
  }

  /**
   * Extracts raw session telemetry from a Keycloak user authentication event.
   *
   * @param session active KeycloakSession
   * @param config anomaly detector configuration
   * @param event intercepted user authentication Event
   * @return SessionTelemetry populated with context values
   */
  public SessionTelemetry extractFromEvent(
      KeycloakSession session, AnomalyConfig config, Event event) {
    if (event == null) {
      return SessionTelemetry.builder().build();
    }

    long eventTime = event.getTime() > 0 ? event.getTime() : System.currentTimeMillis();
    ZonedDateTime zdt = Instant.ofEpochMilli(eventTime).atZone(ZoneOffset.UTC);

    double hour = zdt.getHour() + zdt.getMinute() / 60.0 + zdt.getSecond() / 3600.0;
    // Monday = 0, Sunday = 6 (matching Python datetime.weekday())
    double dayOfWeek = (double) (zdt.getDayOfWeek().getValue() - 1);

    Map<String, String> details =
        event.getDetails() != null ? event.getDetails() : Collections.emptyMap();

    double geoDistance = parseDoubleDetail(details, "geo_distance", "geoDistance", 0.0);
    double sessionDuration = parseDoubleDetail(details, "session_duration", "sessionDuration", 0.0);
    double resourceAccessCount =
        parseDoubleDetail(details, "resource_access_count", "resourceAccessCount", 1.0);
    double dataTransferMb = parseDoubleDetail(details, "data_transfer_mb", "dataTransferMb", 0.0);
    double actionCount = parseDoubleDetail(details, "action_count", "actionCount", 1.0);

    double failedLoginCount = 0.0;
    double concurrentSessions = 1.0;
    boolean isPrivileged = false;

    String realmId = event.getRealmId();
    String userId = event.getUserId();
    String sessionId = event.getSessionId();
    String ipAddress = event.getIpAddress();
    String eventType = event.getType() != null ? event.getType().name() : "UNKNOWN";

    if (session != null && realmId != null) {
      try {
        RealmModel realm = session.realms().getRealm(realmId);
        if (realm != null && userId != null) {
          UserModel user = session.users().getUserById(realm, userId);
          if (user != null) {
            Set<String> privilegedRoles =
                config != null ? config.privilegedRoles() : Collections.emptySet();
            isPrivileged = isUserPrivileged(user, privilegedRoles);

            // Calculate active concurrent sessions
            UserSessionProvider sessionProvider = session.sessions();
            if (sessionProvider != null) {
              try {
                long activeSessions = sessionProvider.getUserSessionsStream(realm, user).count();
                concurrentSessions = Math.max(1.0, (double) activeSessions);
              } catch (Exception e) {
                LOG.debugf(
                    "Failed to count concurrent sessions for user %s: %s", userId, e.getMessage());
              }
            }

            // Retrieve login failure count if available
            try {
              if (session.loginFailures() != null) {
                UserLoginFailureModel failureModel =
                    session.loginFailures().getUserLoginFailure(realm, user.getId());
                if (failureModel != null) {
                  failedLoginCount = (double) failureModel.getNumFailures();
                }
              }
            } catch (Exception e) {
              LOG.debugf("Failed to query login failures for user %s: %s", userId, e.getMessage());
            }
          }
        }
      } catch (Exception e) {
        LOG.warnf("Error enriching telemetry from Keycloak context: %s", e.getMessage());
      }
    }

    // Override with explicit details if present
    if (details.containsKey("failed_login_count")) {
      failedLoginCount =
          parseDoubleDetail(details, "failed_login_count", "failedLoginCount", failedLoginCount);
    }
    if (details.containsKey("concurrent_sessions")) {
      concurrentSessions =
          parseDoubleDetail(
              details, "concurrent_sessions", "concurrentSessions", concurrentSessions);
    }
    if (details.containsKey("is_privileged")) {
      isPrivileged = Boolean.parseBoolean(details.get("is_privileged"));
    }

    return SessionTelemetry.builder()
        .hour(hour)
        .dayOfWeek(dayOfWeek)
        .geoDistance(geoDistance)
        .sessionDuration(sessionDuration)
        .resourceAccessCount(resourceAccessCount)
        .failedLoginCount(failedLoginCount)
        .dataTransferMb(dataTransferMb)
        .concurrentSessions(concurrentSessions)
        .actionCount(actionCount)
        .isPrivileged(isPrivileged)
        .userId(userId)
        .realmId(realmId)
        .sessionId(sessionId)
        .ipAddress(ipAddress)
        .timestamp(eventTime)
        .eventType(eventType)
        .build();
  }

  /**
   * Extracts raw session telemetry from a Keycloak administrative event.
   *
   * @param session active KeycloakSession
   * @param config anomaly detector configuration
   * @param event intercepted AdminEvent
   * @return SessionTelemetry populated with administrative event values
   */
  public SessionTelemetry extractFromAdminEvent(
      KeycloakSession session, AnomalyConfig config, AdminEvent event) {
    if (event == null) {
      return SessionTelemetry.builder().build();
    }

    long eventTime = event.getTime() > 0 ? event.getTime() : System.currentTimeMillis();
    ZonedDateTime zdt = Instant.ofEpochMilli(eventTime).atZone(ZoneOffset.UTC);

    double hour = zdt.getHour() + zdt.getMinute() / 60.0 + zdt.getSecond() / 3600.0;
    double dayOfWeek = (double) (zdt.getDayOfWeek().getValue() - 1);

    String userId = null;
    String realmId = event.getRealmId();
    String ipAddress = null;

    if (event.getAuthDetails() != null) {
      userId = event.getAuthDetails().getUserId();
      ipAddress = event.getAuthDetails().getIpAddress();
    }

    String eventType =
        event.getOperationType() != null ? event.getOperationType().name() : "ADMIN_OPERATION";

    boolean isPrivileged = true; // Admin events are privileged by default
    double concurrentSessions = 1.0;

    if (session != null && realmId != null && userId != null) {
      try {
        RealmModel realm = session.realms().getRealm(realmId);
        if (realm != null) {
          UserModel user = session.users().getUserById(realm, userId);
          if (user != null) {
            UserSessionProvider sessionProvider = session.sessions();
            if (sessionProvider != null) {
              try {
                long activeSessions = sessionProvider.getUserSessionsStream(realm, user).count();
                concurrentSessions = Math.max(1.0, (double) activeSessions);
              } catch (Exception e) {
                LOG.debugf("Failed to count admin concurrent sessions: %s", e.getMessage());
              }
            }
          }
        }
      } catch (Exception e) {
        LOG.warnf("Error enriching admin telemetry from Keycloak context: %s", e.getMessage());
      }
    }

    return SessionTelemetry.builder()
        .hour(hour)
        .dayOfWeek(dayOfWeek)
        .geoDistance(0.0)
        .sessionDuration(0.0)
        .resourceAccessCount(1.0)
        .failedLoginCount(0.0)
        .dataTransferMb(0.0)
        .concurrentSessions(concurrentSessions)
        .actionCount(1.0)
        .isPrivileged(isPrivileged)
        .userId(userId)
        .realmId(realmId)
        .sessionId(null)
        .ipAddress(ipAddress)
        .timestamp(eventTime)
        .eventType(eventType)
        .build();
  }

  /**
   * Determines whether the user possesses any configured privileged roles.
   *
   * @param user Keycloak UserModel
   * @param privilegedRoles Set of role names designating administrative privileges
   * @return true if user possesses at least one privileged role
   */
  public static boolean isUserPrivileged(UserModel user, Set<String> privilegedRoles) {
    if (user == null || privilegedRoles == null || privilegedRoles.isEmpty()) {
      return false;
    }

    try {
      return user.getRealmRoleMappingsStream()
          .map(RoleModel::getName)
          .anyMatch(privilegedRoles::contains);
    } catch (Exception e) {
      LOG.warnf("Failed to evaluate role mappings for user %s: %s", user.getId(), e.getMessage());
      return false;
    }
  }

  private static double parseDoubleDetail(
      Map<String, String> details, String primaryKey, String secondaryKey, double defaultValue) {
    if (details == null) {
      return defaultValue;
    }
    String val = details.get(primaryKey);
    if (val == null && secondaryKey != null) {
      val = details.get(secondaryKey);
    }
    if (val != null) {
      try {
        return Double.parseDouble(val.trim());
      } catch (NumberFormatException ignored) {
        // Fall back to default
      }
    }
    return defaultValue;
  }
}
