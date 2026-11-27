import type { ModelKind } from "./types";
type ModelGuide = {
  title: string;
  description: string;
  selected: string;
  output: string;
  concept: string;
  training: string;
  input: string;
  impact: string;
  strength: string;
  limitation: string;
  methods: [string, string][];
  metrics: [string, string, number, string][];
  sample: string;
};
export const guides: Record<ModelKind, ModelGuide> = {
  regression: {
    title: "Regression — Predicting Rainfall Amount",
    description: "Estimate a continuous value for next-day rainfall.",
    selected: "Polynomial Ridge Regression",
    output: "Next-day rainfall in mm",
    concept:
      "Regression learns a relationship between independent variables, such as humidity, temperature and recent rainfall, and a dependent variable: the next day’s rainfall amount. A continuous target lets the model estimate how much rain may fall.",
    training:
      "Polynomial terms represent interactions and curved relationships between weather variables. Ridge regularization penalizes large coefficients to control sensitivity to the training observations. Fit the transformations on earlier observations and evaluate on later dates.",
    input:
      "Schema-defined weather observations, seasonal features and prior rainfall history for one location.",
    impact:
      "The numerical estimate describes rainfall magnitude. Compare its error in millimetres with the ensemble estimate and inspect residuals during heavy rainfall.",
    strength:
      "A regularized baseline can represent moderate curvature while limiting unstable coefficients.",
    limitation:
      "Rare downpours and relationships outside the training range can produce large errors. Polynomial terms also increase the number of inputs.",
    methods: [
      [
        "Multiple Linear Regression",
        "Fits one additive linear relationship between the predictors and rainfall amount.",
      ],
      [
        "Ridge Regression",
        "Adds an L2 penalty to shrink coefficients when inputs are correlated.",
      ],
      [
        "Polynomial Ridge Regression",
        "Expands the input features into polynomial terms, then fits a regularized linear model.",
      ],
    ],
    metrics: [
      ["mae", "MAE", 3.18, "mm"],
      ["rmse", "RMSE", 7.13, "mm"],
      ["r2", "R²", 0.427, ""],
    ],
    sample: "Held-out 2025 test set",
  },
  classification: {
    title: "Classification — Will It Rain Tomorrow?",
    description: "Classify next-day rainfall using a 1 mm event threshold.",
    selected: "K-Nearest Neighbors, K = 21",
    output: "Rain or No Rain",
    concept:
      "Supervised classification learns from observations with known class labels. A day with next-day rainfall below 1 mm belongs to No Rain. A day reaching at least 1 mm belongs to Rain.",
    training:
      "The KNN pipeline compares a transformed input to stored labeled training observations. It uses the 21 nearest neighbors under the fitted distance and voting rules to assign a class.",
    input:
      "The fitted classifier’s weather and historical features, transformed using its saved preprocessing steps.",
    impact:
      "Classification answers whether rain reaches 1 mm. Regression estimates the amount in millimetres. A rain label alone gives no estimate of intensity.",
    strength:
      "Local groups of similar historical days can capture class boundaries without a fixed linear form.",
    limitation:
      "Distance is sensitive to scaling and the density of training examples. A neighbor vote fraction can be poorly calibrated.",
    methods: [
      [
        "K-Nearest Neighbors",
        "Assigns a label using nearby observations in the transformed feature space.",
      ],
      [
        "Logistic Regression",
        "Maps a weighted combination of inputs to a binary class probability.",
      ],
      [
        "Decision Tree",
        "Splits observations into groups using successive feature thresholds.",
      ],
      [
        "Support Vector Machine",
        "Finds a separating boundary with a margin between classes.",
      ],
      [
        "Gaussian Naive Bayes",
        "Uses class-specific Gaussian feature distributions and a conditional independence assumption.",
      ],
    ],
    metrics: [
      ["accuracy", "Accuracy", 0.8799, "%"],
      ["macro_f1", "Macro-F1", 0.869, ""],
      ["rain_recall", "Rain recall", 0.8552, "%"],
    ],
    sample: "Held-out 2025 test set",
  },
  ensemble: {
    title: "Ensemble Learning — Improving Rainfall Estimation",
    description: "Compare tree-based approaches to estimating rainfall amount.",
    selected: "Extra Trees Regressor",
    output: "Independent next-day rainfall estimate in mm",
    concept:
      "Ensemble learning combines multiple estimators. Individual trees partition the feature space into regions, capturing nonlinear interactions between variables such as season, humidity and past rainfall.",
    training:
      "Extra Trees fits diverse trees with randomized candidate splits. Each tree produces a rainfall estimate from the examples in its terminal leaf. The final estimate is the arithmetic mean of the tree outputs.",
    input:
      "The selected ensemble pipeline’s schema-aligned observations and engineered rainfall features.",
    impact:
      "Compare Extra Trees with Polynomial Ridge on the same test period. Averaging trees may reduce variance, while the relative performance depends on the available data and event type.",
    strength:
      "Trees accommodate nonlinear relationships and feature interactions with little manual specification.",
    limitation:
      "Predictions depend on conditions represented in training. Rare extremes may be underestimated and feature importance can be shared across correlated inputs.",
    methods: [
      [
        "Random Forest Regressor",
        "Averages trees usually trained on bootstrap samples and random feature subsets.",
      ],
      [
        "Extra Trees Regressor",
        "Averages randomized trees with additional randomness in candidate split thresholds.",
      ],
      [
        "Histogram Gradient Boosting",
        "Builds trees sequentially to correct earlier errors, using binned features to reduce computation.",
      ],
    ],
    metrics: [
      ["mae", "MAE", 3.02, "mm"],
      ["rmse", "RMSE", 7.01, "mm"],
      ["r2", "R²", 0.445, ""],
    ],
    sample: "Held-out 2025 test set",
  },
  clustering: {
    title: "Clustering — Discovering Weather Patterns",
    description:
      "Group historical observations by similarity in their weather features.",
    selected: "K-Means with 2 clusters",
    output: "Weather pattern of the input observation",
    concept:
      "Unsupervised learning looks for structure without next-day target labels. The fitted K-Means model groups observations around two centroids in a transformed weather-feature space.",
    training:
      "K-Means alternates assigning each training point to a nearby centroid and updating the centroids. Use the saved centroids and preprocessing pipeline to assign new observations.",
    input:
      "Weather conditions on the input date, using the feature set and scaling learned during fitting.",
    impact:
      "The two historical patterns describe relatively drier and wetter conditions. The assignment describes the supplied observation. It does not forecast tomorrow’s weather.",
    strength:
      "Clusters summarize common weather regimes and help compare the mix of conditions across locations.",
    limitation:
      "Assignments depend on feature scales and the selected number of clusters. Overlapping weather regimes can have ambiguous borders.",
    methods: [
      [
        "K-Means clustering",
        "Partitions the feature space by minimizing squared distances to cluster centers.",
      ],
      [
        "Hierarchical clustering",
        "Successively merges similar groups. A dendrogram shows the nested structure and the effect of choosing a cut height.",
      ],
      [
        "Elbow method",
        "Compare inertia across candidate K values and look for diminishing reductions in within-cluster dispersion.",
      ],
      [
        "Silhouette score",
        "Compares within-cluster cohesion with separation from the nearest other cluster. Higher scores indicate better separation.",
      ],
      [
        "Davies–Bouldin score",
        "Compares within-cluster spread with between-centroid distance. Lower scores indicate more compact, separated clusters.",
      ],
    ],
    metrics: [
      ["silhouette", "Silhouette", 0.367, ""],
      ["davies_bouldin", "Davies–Bouldin", 1.119, ""],
    ],
    sample: "Sampled training observations",
  },
};
