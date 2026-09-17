package plugins.anomalydetector.service;

import java.util.concurrent.CompletableFuture;
import plugins.anomalydetector.model.AnomalyScoreResult;
import plugins.anomalydetector.model.SessionTelemetry;

/** Common abstraction for session anomaly scoring engines (REST and Embedded ONNX). */
public interface AnomalyScoringClient extends AutoCloseable {

  /**
   * Scores raw session telemetry asynchronously.
   *
   * @param telemetry raw session telemetry
   * @return CompletableFuture resolving to the anomaly verdict and attribution
   */
  CompletableFuture<AnomalyScoreResult> scoreAsync(SessionTelemetry telemetry);

  /**
   * Scores raw session telemetry synchronously.
   *
   * @param telemetry raw session telemetry
   * @return AnomalyScoreResult
   */
  AnomalyScoreResult score(SessionTelemetry telemetry);

  @Override
  default void close() {
    // Default no-op
  }
}
