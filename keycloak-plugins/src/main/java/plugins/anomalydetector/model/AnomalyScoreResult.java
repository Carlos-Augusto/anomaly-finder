package plugins.anomalydetector.model;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.Collections;
import java.util.Map;

/**
 * Anomaly scoring verdict and MDR root-cause feature attribution result.
 *
 * <p>Aligned with the data contract in ADR-007, ADR-009, and ADR-010.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record AnomalyScoreResult(
    @JsonProperty("is_anomaly") boolean isAnomaly,
    @JsonProperty("reconstruction_error") double reconstructionError,
    @JsonProperty("threshold") double threshold,
    @JsonProperty("is_privileged") boolean isPrivileged,
    @JsonProperty("model_group") String modelGroup,
    @JsonProperty("top_signal") String topSignal,
    @JsonProperty("top_signal_error") double topSignalError,
    @JsonProperty("feature_attribution") Map<String, Double> featureAttribution) {

  public AnomalyScoreResult {
    featureAttribution =
        featureAttribution != null
            ? Collections.unmodifiableMap(featureAttribution)
            : Collections.emptyMap();
  }

  /**
   * Constructs a benign default verdict used during fail-open scenarios (e.g. timeout or network
   * outage).
   */
  public static AnomalyScoreResult failOpen(boolean isPrivileged, String reason) {
    return new AnomalyScoreResult(
        false,
        0.0,
        0.0,
        isPrivileged,
        isPrivileged ? "privileged" : "standard",
        "none (fail-open: " + reason + ")",
        0.0,
        Collections.emptyMap());
  }

  public static Builder builder() {
    return new Builder();
  }

  public static class Builder {
    private boolean isAnomaly;
    private double reconstructionError;
    private double threshold;
    private boolean isPrivileged;
    private String modelGroup = "standard";
    private String topSignal = "none";
    private double topSignalError;
    private Map<String, Double> featureAttribution = Collections.emptyMap();

    public Builder isAnomaly(boolean isAnomaly) {
      this.isAnomaly = isAnomaly;
      return this;
    }

    public Builder reconstructionError(double reconstructionError) {
      this.reconstructionError = reconstructionError;
      return this;
    }

    public Builder threshold(double threshold) {
      this.threshold = threshold;
      return this;
    }

    public Builder isPrivileged(boolean isPrivileged) {
      this.isPrivileged = isPrivileged;
      this.modelGroup = isPrivileged ? "privileged" : "standard";
      return this;
    }

    public Builder modelGroup(String modelGroup) {
      this.modelGroup = modelGroup;
      return this;
    }

    public Builder topSignal(String topSignal) {
      this.topSignal = topSignal;
      return this;
    }

    public Builder topSignalError(double topSignalError) {
      this.topSignalError = topSignalError;
      return this;
    }

    public Builder featureAttribution(Map<String, Double> featureAttribution) {
      this.featureAttribution = featureAttribution;
      return this;
    }

    public AnomalyScoreResult build() {
      return new AnomalyScoreResult(
          isAnomaly,
          reconstructionError,
          threshold,
          isPrivileged,
          modelGroup,
          topSignal,
          topSignalError,
          featureAttribution);
    }
  }
}
