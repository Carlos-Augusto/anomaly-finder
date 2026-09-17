package plugins.anomalydetector.model;

import com.fasterxml.jackson.databind.JsonNode;

/**
 * Encapsulates mean and standard deviation scaling statistics for continuous feature
 * standardization.
 *
 * <p>Implements z-score standardization {@code z = (x - mean) / scale} aligned with scikit-learn's
 * {@code StandardScaler} used during model training (ADR-010).
 */
public record FeatureScaler(float[] mean, float[] scale) {

  public FeatureScaler {
    mean = mean != null ? mean.clone() : new float[0];
    scale = scale != null ? scale.clone() : new float[0];
  }

  /**
   * Applies continuous standard scaling to the 11-dimensional raw feature vector.
   *
   * @param rawFeatures 11-dimensional engineered feature array
   * @return standardized feature array
   */
  public float[] transform(float[] rawFeatures) {
    if (rawFeatures == null) {
      return new float[0];
    }
    float[] scaled = new float[rawFeatures.length];
    for (int i = 0; i < rawFeatures.length; i++) {
      float m = i < mean.length ? mean[i] : 0.0f;
      float s = i < scale.length && scale[i] != 0.0f ? scale[i] : 1.0f;
      scaled[i] = (rawFeatures[i] - m) / s;
    }
    return scaled;
  }

  /**
   * Parses a FeatureScaler instance from a JSON node containing 'mean' and 'scale' arrays.
   *
   * @param node JSON node with mean and scale arrays
   * @return FeatureScaler or null if invalid
   */
  public static FeatureScaler fromJson(JsonNode node) {
    if (node == null || !node.has("mean") || !node.has("scale")) {
      return null;
    }
    JsonNode meanNode = node.get("mean");
    JsonNode scaleNode = node.get("scale");
    if (!meanNode.isArray() || !scaleNode.isArray()) {
      return null;
    }

    int len = meanNode.size();
    float[] mean = new float[len];
    float[] scale = new float[len];
    for (int i = 0; i < len; i++) {
      mean[i] = (float) meanNode.get(i).asDouble();
      scale[i] = (float) scaleNode.get(i).asDouble();
    }
    return new FeatureScaler(mean, scale);
  }
}
