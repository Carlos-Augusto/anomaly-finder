package plugins.anomalydetector.service;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import org.jboss.logging.Logger;
import plugins.anomalydetector.model.AnomalyConfig;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.FeatureScaler;
import plugins.anomalydetector.model.SessionTelemetry;

/**
 * Embedded in-process anomaly scoring client using Microsoft ONNX Runtime Java.
 *
 * <p>Executes autoencoder reconstruction with continuous feature standardization, isolates standard
 * vs privileged user topologies, and performs dynamic 99th-percentile threshold checks and
 * per-feature error attribution.
 */
public class EmbeddedOnnxAnomalyClient implements AnomalyScoringClient {

  private static final Logger LOG = Logger.getLogger(EmbeddedOnnxAnomalyClient.class);

  private final AnomalyConfig config;
  private final OrtEnvironment env;
  private OrtSession sessionStandard;
  private OrtSession sessionPrivileged;
  private FeatureScaler scalerStandard;
  private FeatureScaler scalerPrivileged;
  private double thresholdStandard = 0.5;
  private double thresholdPrivileged = 0.5;
  private boolean initialized = false;

  public EmbeddedOnnxAnomalyClient(AnomalyConfig config) {
    this.config = config;
    OrtEnvironment ortEnv = null;
    try {
      ortEnv = OrtEnvironment.getEnvironment();
    } catch (Throwable t) {
      LOG.warnf("Failed to obtain OrtEnvironment: %s", t.getMessage());
    }
    this.env = ortEnv;
    initialize();
  }

  public EmbeddedOnnxAnomalyClient(
      AnomalyConfig config,
      OrtEnvironment env,
      OrtSession sessionStandard,
      OrtSession sessionPrivileged,
      FeatureScaler scalerStandard,
      FeatureScaler scalerPrivileged,
      double thresholdStandard,
      double thresholdPrivileged) {
    this.config = config;
    this.env = env;
    this.sessionStandard = sessionStandard;
    this.sessionPrivileged = sessionPrivileged;
    this.scalerStandard = scalerStandard;
    this.scalerPrivileged = scalerPrivileged;
    this.thresholdStandard = thresholdStandard;
    this.thresholdPrivileged = thresholdPrivileged;
    this.initialized = sessionStandard != null;
  }

  private synchronized void initialize() {
    if (env == null) {
      LOG.warn("OrtEnvironment is not available; embedded ONNX scoring will operate fail-open.");
      return;
    }

    loadThresholds();
    loadScalers();

    try {
      OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
      if (config.modelStandardPath() != null && new File(config.modelStandardPath()).exists()) {
        this.sessionStandard = env.createSession(config.modelStandardPath(), opts);
        LOG.infof("Loaded standard ONNX model from: %s", config.modelStandardPath());
      } else {
        LOG.infof(
            "Standard ONNX model not found at '%s'. Embedded scoring will operate in fail-open mode.",
            config.modelStandardPath());
      }

      if (config.modelPrivilegedPath() != null && new File(config.modelPrivilegedPath()).exists()) {
        this.sessionPrivileged = env.createSession(config.modelPrivilegedPath(), opts);
        LOG.infof("Loaded privileged ONNX model from: %s", config.modelPrivilegedPath());
      } else if (this.sessionStandard != null) {
        this.sessionPrivileged = this.sessionStandard;
      }

      this.initialized = this.sessionStandard != null;
    } catch (Exception e) {
      LOG.warnf("Error initializing ONNX runtime sessions: %s", e.getMessage());
      this.initialized = false;
    }
  }

  private void loadThresholds() {
    if (config.thresholdsPath() == null) {
      return;
    }
    try {
      Path path = Path.of(config.thresholdsPath());
      if (Files.exists(path)) {
        ObjectMapper mapper = new ObjectMapper();
        JsonNode node = mapper.readTree(path.toFile());
        if (node.has("threshold_standard")) {
          this.thresholdStandard = node.get("threshold_standard").asDouble(0.5);
        }
        if (node.has("threshold_privileged")) {
          this.thresholdPrivileged = node.get("threshold_privileged").asDouble(0.5);
        }
        LOG.infof(
            "Loaded thresholds from %s: standard=%.4f, privileged=%.4f",
            config.thresholdsPath(), thresholdStandard, thresholdPrivileged);
      }
    } catch (Exception e) {
      LOG.warnf("Failed to read thresholds from %s: %s", config.thresholdsPath(), e.getMessage());
    }
  }

  private void loadScalers() {
    if (config.scalersPath() == null) {
      return;
    }
    try {
      Path path = Path.of(config.scalersPath());
      if (Files.exists(path)) {
        ObjectMapper mapper = new ObjectMapper();
        JsonNode node = mapper.readTree(path.toFile());
        if (node.has("standard")) {
          this.scalerStandard = FeatureScaler.fromJson(node.get("standard"));
        } else if (node.has("mean")) {
          this.scalerStandard = FeatureScaler.fromJson(node);
        }

        if (node.has("privileged")) {
          this.scalerPrivileged = FeatureScaler.fromJson(node.get("privileged"));
        } else {
          this.scalerPrivileged = this.scalerStandard;
        }

        LOG.infof("Loaded feature scalers from %s", config.scalersPath());
      } else {
        LOG.infof("Feature scalers file not found at %s", config.scalersPath());
      }
    } catch (Exception e) {
      LOG.warnf("Failed to read feature scalers from %s: %s", config.scalersPath(), e.getMessage());
    }
  }

  @Override
  public CompletableFuture<AnomalyScoreResult> scoreAsync(SessionTelemetry telemetry) {
    return CompletableFuture.supplyAsync(() -> score(telemetry));
  }

  @Override
  public AnomalyScoreResult score(SessionTelemetry telemetry) {
    if (telemetry == null) {
      return AnomalyScoreResult.failOpen(false, "Null telemetry payload");
    }

    boolean isPrivileged = telemetry.isPrivileged();
    if (!initialized || env == null) {
      if (config.failOpen()) {
        return AnomalyScoreResult.failOpen(isPrivileged, "ONNX model sessions not initialized");
      }
      throw new RuntimeException("ONNX model sessions not initialized and fail-open is disabled");
    }

    OrtSession session = isPrivileged ? sessionPrivileged : sessionStandard;
    if (session == null) {
      session = sessionStandard;
    }
    if (session == null) {
      if (config.failOpen()) {
        return AnomalyScoreResult.failOpen(isPrivileged, "No active ONNX session available");
      }
      throw new RuntimeException("No active ONNX session available for inference");
    }

    double threshold = isPrivileged ? thresholdPrivileged : thresholdStandard;
    String modelGroup = isPrivileged ? "privileged" : "standard";

    try {
      float[] rawFeatures = KeycloakSessionFeatureExtractor.engineerFeatures(telemetry);

      FeatureScaler scaler = isPrivileged ? scalerPrivileged : scalerStandard;
      if (scaler == null && scalerStandard != null) {
        scaler = scalerStandard;
      }

      if (scaler == null) {
        LOG.warn("Feature scaler not initialized; scoring with unscaled features.");
        if (!config.failOpen()) {
          throw new IllegalStateException("Feature scaler not available and fail-open disabled");
        }
      }

      float[] scaledFeatures = scaler != null ? scaler.transform(rawFeatures) : rawFeatures;
      float[][] inputBatch = new float[][] {scaledFeatures};

      String inputName = session.getInputNames().iterator().next();
      try (OnnxTensor inputTensor = OnnxTensor.createTensor(env, inputBatch);
          OrtSession.Result result =
              session.run(Collections.singletonMap(inputName, inputTensor))) {

        float[][] reconstructed = (float[][]) result.get(0).getValue();
        float[] reconVector = reconstructed[0];

        double totalSqError = 0.0;
        int dim = KeycloakSessionFeatureExtractor.FEATURE_DIMENSION;
        Map<String, Double> attributions = new LinkedHashMap<>();

        String topSignal = "none";
        double maxError = -1.0;

        for (int i = 0; i < dim; i++) {
          String featName = KeycloakSessionFeatureExtractor.ENGINEERED_FEATURE_NAMES.get(i);
          double diff = scaledFeatures[i] - reconVector[i];
          double sqErr = diff * diff;
          totalSqError += sqErr;
          attributions.put(featName, sqErr);

          if (sqErr > maxError) {
            maxError = sqErr;
            topSignal = featName;
          }
        }

        double reconstructionError = totalSqError / dim;
        boolean isAnomaly = reconstructionError > threshold;

        return AnomalyScoreResult.builder()
            .isAnomaly(isAnomaly)
            .reconstructionError(reconstructionError)
            .threshold(threshold)
            .isPrivileged(isPrivileged)
            .modelGroup(modelGroup)
            .topSignal(topSignal)
            .topSignalError(maxError >= 0 ? maxError : 0.0)
            .featureAttribution(attributions)
            .build();
      }
    } catch (Exception e) {
      LOG.warnf("Embedded ONNX scoring failed: %s", e.getMessage());
      if (config.failOpen()) {
        return AnomalyScoreResult.failOpen(isPrivileged, e.getMessage());
      }
      throw new RuntimeException("Embedded ONNX scoring failed", e);
    }
  }

  public boolean isInitialized() {
    return initialized;
  }

  public double getThresholdStandard() {
    return thresholdStandard;
  }

  public double getThresholdPrivileged() {
    return thresholdPrivileged;
  }

  public FeatureScaler getScalerStandard() {
    return scalerStandard;
  }

  public FeatureScaler getScalerPrivileged() {
    return scalerPrivileged;
  }

  @Override
  public void close() {
    try {
      if (sessionStandard != null) {
        sessionStandard.close();
      }
      if (sessionPrivileged != null && sessionPrivileged != sessionStandard) {
        sessionPrivileged.close();
      }
    } catch (Exception e) {
      LOG.warnf("Error closing ONNX sessions: %s", e.getMessage());
    }
  }
}
