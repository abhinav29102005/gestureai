export type ActivityStat = {
  name: string;
  count: number;
  avgConf: number;
  avgImp?: number[];
};

export type TimelineEntry = {
  index: number;
  activity: string;
  confidence: number;
  attention: number[];
  local_imp: number[];
};

export type LiveSample = {
  index: number;
  activity: string;
  confidence: number;
  local_imp: number[];
  raw_window: number[][];
};

export type SubjectData = {
  subjectId: string;
  totalFrames: number;
  activityStats: ActivityStat[];
  timeline: TimelineEntry[];
  liveSamples?: LiveSample[];
};

export type SubjectSummary = {
  id: string;
  totalFrames: number;
  topActivity: string;
  avgConf: number;
};

export type GlobalStats = {
  totalSubjects: number;
  totalFrames: number;
  activityBreakdown: { name: string; count: number; avgConf: number }[];
  avgSensorImp: number[];
  subjectSummaries: SubjectSummary[];
};

export type MLModelMetric = {
  Accuracy: number;
  Sensitivity: number;
  Specificity: number;
  Precision: number;
  Recall: number;
  F1_Weighted: number;
  F1_Macro: number;
  Train_Time_Sec: number;
};

export type RegressionMetric = {
  RMSE: number;
  MAE: number;
  R2: number;
  Correlation: number;
};

export type ClusteringMetrics = {
  Agglomerative_Silhouette: number;
  KMeans_Silhouette: number;
  DBSCAN_Clusters_Found: number;
  DBSCAN_Noise_Points: number;
  PCA_Explained_Variance_Ratio: number[];
};

export type AssociationRule = {
  Antecedent: string;
  Consequent: string;
  Transition_Count?: number;
  Support: number;
  Confidence: number;
  Lift: number;
};

export const SENSOR_LABELS = ["Acc X", "Acc Y", "Acc Z", "Acc Res", "Gyro X", "Gyro Y", "Gyro Z", "Gyro Res"];

export const ACTIVITY_COLORS: Record<string, string> = {
  walking: "#16A34A",
  jogging: "#EC4899",
  stairs: "#2563EB",
  sitting: "#EAB308",
  standing: "#9333EA",
  typing: "#06B6D4",
  writing: "#EA580C",
  "eating pasta": "#D97706",
  "eating sandwich": "#65A30D",
  "eating chips": "#DB2777",
  "folding clothes": "#7C3AED",
  "playing catch": "#0D9488",
  kicking: "#DC2626",
  dribbling: "#F97316",
  drinking: "#0891B2",
  "eating soup": "#B45309",
  clapping: "#059669",
  "brushing teeth": "#4F46E5",
};

export function getActivityColor(activity: string): string {
  return ACTIVITY_COLORS[activity.toLowerCase()] ?? "#09090B";
}

export function formatPercent(value: number, decimals = 1): string {
  return `${(value * 100).toFixed(decimals)}%`;
}

export function formatNumber(n: number | null | undefined): string {
  if (n === null || n === undefined || isNaN(n)) return "0";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return n.toString();
}
