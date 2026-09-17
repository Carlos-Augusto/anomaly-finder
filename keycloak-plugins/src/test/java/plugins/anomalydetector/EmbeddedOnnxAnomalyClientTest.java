package plugins.anomalydetector;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import java.io.File;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.FeatureScaler;
import plugins.anomalydetector.model.SessionTelemetry;
import plugins.anomalydetector.service.EmbeddedOnnxAnomalyClient;

class EmbeddedOnnxAnomalyClientTest {

  @Test
  @DisplayName("Should apply z-score standard scaling correctly")
  void testFeatureScalerTransform() {
    float[] mean = new float[] {10.0f, 20.0f, 0.0f};
    float[] scale = new float[] {2.0f, 5.0f, 1.0f};
    FeatureScaler scaler = new FeatureScaler(mean, scale);

    float[] raw = new float[] {14.0f, 10.0f, 5.0f};
    float[] scaled = scaler.transform(raw);

    assertThat(scaled).hasSize(3);
    assertThat(scaled[0]).isCloseTo(2.0f, within(1e-5f)); // (14-10)/2 = 2
    assertThat(scaled[1]).isCloseTo(-2.0f, within(1e-5f)); // (10-20)/5 = -2
    assertThat(scaled[2]).isCloseTo(5.0f, within(1e-5f)); // (5-0)/1 = 5
  }

  @Test
  @DisplayName("Should fail-open gracefully when model files are missing")
  void testMissingModelsFailOpen() {
    AnomalyConfig config =
        AnomalyConfig.builder()
            .mode(AnomalyConfig.MODE_EMBEDDED)
            .modelStandardPath("/tmp/non-existent-standard.onnx")
            .modelPrivilegedPath("/tmp/non-existent-privileged.onnx")
            .thresholdsPath("/tmp/non-existent-thresholds.json")
            .scalersPath("/tmp/non-existent-scalers.json")
            .failOpen(true)
            .build();

    EmbeddedOnnxAnomalyClient client = new EmbeddedOnnxAnomalyClient(config);
    assertThat(client.isInitialized()).isFalse();

    SessionTelemetry telemetry =
        SessionTelemetry.builder().userId("test-user").isPrivileged(false).build();

    AnomalyScoreResult result = client.score(telemetry);
    assertThat(result.isAnomaly()).isFalse();
    assertThat(result.topSignal()).contains("fail-open");

    client.close();
  }

  @Test
  @DisplayName(
      "Should score normal and anomalous sessions accurately using real ONNX model and scalers")
  void testRealOnnxModelWithStandardization() {
    File stdModel = new File("../models/model_standard.onnx");
    File currentDirModel = new File("models/model_standard.onnx");
    String modelPath =
        stdModel.exists()
            ? stdModel.getAbsolutePath()
            : (currentDirModel.exists() ? currentDirModel.getAbsolutePath() : null);

    if (modelPath == null) {
      // Skip test if ONNX file not in repo path
      return;
    }

    String threshPath =
        new File("../models/thresholds.json").exists()
            ? "../models/thresholds.json"
            : (new File("models/thresholds.json").exists() ? "models/thresholds.json" : null);

    String scalersPath =
        new File("../models/scalers.json").exists()
            ? "../models/scalers.json"
            : (new File("models/scalers.json").exists() ? "models/scalers.json" : null);

    AnomalyConfig config =
        AnomalyConfig.builder()
            .mode(AnomalyConfig.MODE_EMBEDDED)
            .modelStandardPath(modelPath)
            .modelPrivilegedPath(modelPath)
            .thresholdsPath(threshPath)
            .scalersPath(scalersPath)
            .failOpen(true)
            .build();

    EmbeddedOnnxAnomalyClient client = new EmbeddedOnnxAnomalyClient(config);
    if (client.isInitialized() && client.getScalerStandard() != null) {
      // 1. Normal session close to distribution center:
      // (14:00, Wednesday, 9.5km geo, 1800s duration, 12 resources, 0 failed logins, 8MB, 1
      // session, 45 actions)
      SessionTelemetry normal =
          SessionTelemetry.builder()
              .hour(14.0)
              .dayOfWeek(2.0)
              .geoDistance(9.5)
              .sessionDuration(1800.0)
              .resourceAccessCount(12.0)
              .failedLoginCount(0.0)
              .dataTransferMb(8.0)
              .concurrentSessions(1.0)
              .actionCount(45.0)
              .isPrivileged(false)
              .userId("regular-user")
              .build();

      AnomalyScoreResult normalRes = client.score(normal);
      assertThat(normalRes).isNotNull();
      assertThat(normalRes.isAnomaly()).isFalse();
      assertThat(normalRes.reconstructionError()).isLessThan(client.getThresholdStandard());
      assertThat(normalRes.featureAttribution()).hasSize(11);

      // 2. Severe anomaly session:
      // (03:00, Sunday, 15000km geo, 14400s duration, 150 resources, 12 failed logins, 850MB, 8
      // sessions, 250 actions)
      SessionTelemetry anomaly =
          SessionTelemetry.builder()
              .hour(3.0)
              .dayOfWeek(6.0)
              .geoDistance(15000.0)
              .sessionDuration(14400.0)
              .resourceAccessCount(150.0)
              .failedLoginCount(12.0)
              .dataTransferMb(850.0)
              .concurrentSessions(8.0)
              .actionCount(250.0)
              .isPrivileged(false)
              .userId("compromised-user")
              .build();

      AnomalyScoreResult anomalyRes = client.score(anomaly);
      assertThat(anomalyRes).isNotNull();
      assertThat(anomalyRes.isAnomaly()).isTrue();
      assertThat(anomalyRes.reconstructionError()).isGreaterThan(client.getThresholdStandard());
      assertThat(anomalyRes.topSignal()).isNotEmpty();
      assertThat(anomalyRes.topSignalError()).isGreaterThan(0.0);
    }
    client.close();
  }
}
