package plugins.anomalydetector.model;

import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Raw session telemetry container aligned with ADR-010.
 *
 * <p>Captures the Tier 1 raw behavioral indicators and routing flag extracted from Keycloak
 * authentication/session events.
 */
public record SessionTelemetry(
    @JsonProperty("hour") double hour,
    @JsonProperty("day_of_week") double dayOfWeek,
    @JsonProperty("geo_distance") double geoDistance,
    @JsonProperty("session_duration") double sessionDuration,
    @JsonProperty("resource_access_count") double resourceAccessCount,
    @JsonProperty("failed_login_count") double failedLoginCount,
    @JsonProperty("data_transfer_mb") double dataTransferMb,
    @JsonProperty("concurrent_sessions") double concurrentSessions,
    @JsonProperty("action_count") double actionCount,
    @JsonProperty("is_privileged") boolean isPrivileged,
    @JsonProperty("user_id") String userId,
    @JsonProperty("realm_id") String realmId,
    @JsonProperty("session_id") String sessionId,
    @JsonProperty("ip_address") String ipAddress,
    @JsonProperty("timestamp") long timestamp,
    @JsonProperty("event_type") String eventType) {

  public static Builder builder() {
    return new Builder();
  }

  public static class Builder {
    private double hour;
    private double dayOfWeek;
    private double geoDistance;
    private double sessionDuration;
    private double resourceAccessCount;
    private double failedLoginCount;
    private double dataTransferMb;
    private double concurrentSessions = 1.0;
    private double actionCount;
    private boolean isPrivileged;
    private String userId;
    private String realmId;
    private String sessionId;
    private String ipAddress;
    private long timestamp = System.currentTimeMillis();
    private String eventType;

    public Builder hour(double hour) {
      this.hour = hour;
      return this;
    }

    public Builder dayOfWeek(double dayOfWeek) {
      this.dayOfWeek = dayOfWeek;
      return this;
    }

    public Builder geoDistance(double geoDistance) {
      this.geoDistance = Math.max(0.0, geoDistance);
      return this;
    }

    public Builder sessionDuration(double sessionDuration) {
      this.sessionDuration = Math.max(0.0, sessionDuration);
      return this;
    }

    public Builder resourceAccessCount(double resourceAccessCount) {
      this.resourceAccessCount = Math.max(0.0, resourceAccessCount);
      return this;
    }

    public Builder failedLoginCount(double failedLoginCount) {
      this.failedLoginCount = Math.max(0.0, failedLoginCount);
      return this;
    }

    public Builder dataTransferMb(double dataTransferMb) {
      this.dataTransferMb = Math.max(0.0, dataTransferMb);
      return this;
    }

    public Builder concurrentSessions(double concurrentSessions) {
      this.concurrentSessions = Math.max(1.0, concurrentSessions);
      return this;
    }

    public Builder actionCount(double actionCount) {
      this.actionCount = Math.max(0.0, actionCount);
      return this;
    }

    public Builder isPrivileged(boolean isPrivileged) {
      this.isPrivileged = isPrivileged;
      return this;
    }

    public Builder userId(String userId) {
      this.userId = userId;
      return this;
    }

    public Builder realmId(String realmId) {
      this.realmId = realmId;
      return this;
    }

    public Builder sessionId(String sessionId) {
      this.sessionId = sessionId;
      return this;
    }

    public Builder ipAddress(String ipAddress) {
      this.ipAddress = ipAddress;
      return this;
    }

    public Builder timestamp(long timestamp) {
      this.timestamp = timestamp;
      return this;
    }

    public Builder eventType(String eventType) {
      this.eventType = eventType;
      return this;
    }

    public SessionTelemetry build() {
      return new SessionTelemetry(
          hour,
          dayOfWeek,
          geoDistance,
          sessionDuration,
          resourceAccessCount,
          failedLoginCount,
          dataTransferMb,
          concurrentSessions,
          actionCount,
          isPrivileged,
          userId,
          realmId,
          sessionId,
          ipAddress,
          timestamp,
          eventType);
    }
  }
}
