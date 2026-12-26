export type Label = 'spam' | 'ham';

export interface ModelConfig {
  ngramMin: number;
  ngramMax: number;
  alpha: number;
  removeStopwords: boolean;
  normalizeTokens: boolean;
  minDf: number;
  testSplit: number;
  seed: number;
}

export interface NgramContribution {
  ngram: string;
  order: number;
  count: number;
  spamCount: number;
  hamCount: number;
  logOdds: number;
  impact: number;
  direction: Label;
}

export interface HighlightSpan {
  text: string;
  token: string | null;
  score: number;
}

export interface BayesBreakdown {
  logPriorSpam: number;
  logPriorHam: number;
  logLikelihoodSpam: number;
  logLikelihoodHam: number;
  posteriorScoreSpam: number;
  posteriorScoreHam: number;
}

export interface PredictionStats {
  tokenCount: number;
  ngramCount: number;
  uniqueNgrams: number;
  matchedVocabNgrams: number;
  vocabCoverage: number;
  latencyMs: number;
}

export interface PredictionResult {
  label: Label;
  spamProbability: number;
  hamProbability: number;
  confidence: number;
  logOdds: number;
  bayesBreakdown: BayesBreakdown;
  stats: PredictionStats;
  topSpamSignals: NgramContribution[];
  topHamSignals: NgramContribution[];
  contributions: NgramContribution[];
  highlights: HighlightSpan[];
  config: ModelConfig;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  total: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface MisclassifiedItem {
  id: number;
  actual: Label;
  predicted: Label;
  spamProbability: number;
  subject: string;
}

export interface ModelMetrics {
  config: ModelConfig;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
  auc: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: RocPoint[];
  vocabulary: {
    size: number;
    spamTokens: number;
    hamTokens: number;
    byOrder: Record<string, number>;
  };
  datasetSplit: {
    trainTotal: number;
    trainSpam: number;
    trainHam: number;
    testTotal: number;
    testSpam: number;
    testHam: number;
  };
  trainMs: number;
  misclassified: MisclassifiedItem[];
}

export interface NgramComparisonRow {
  label: string;
  ngramMin: number;
  ngramMax: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  auc: number;
  vocabSize: number;
  trainMs: number;
  confusionMatrix: ConfusionMatrix;
}

export interface TopNgramItem {
  ngram: string;
  order: number;
  spamCount: number;
  hamCount: number;
  totalCount: number;
  logOdds: number;
  probSpamGivenToken: number;
}

export interface TopNgramsResponse {
  spam: TopNgramItem[];
  ham: TopNgramItem[];
  totalMatched: number;
}

export interface SampleEmail {
  id: string;
  title: string;
  category: Label;
  subject: string;
  body: string;
}

export interface DatasetSummary {
  total: number;
  spamCount: number;
  hamCount: number;
  spamRatio: number;
  avgWords: number;
  spamAvgWords: number;
  hamAvgWords: number;
}

export interface DatasetRow {
  id: number;
  label: Label;
  subject: string;
  body: string;
  split: 'train' | 'test';
  wordCount: number;
}

export interface DatasetResponse {
  summary: DatasetSummary;
  rows: DatasetRow[];
}

export interface BatchResultItem {
  index: number;
  subject: string;
  preview: string;
  label: Label;
  spamProbability: number;
  logOdds: number;
  topSignal: string;
}

export interface HistoryItem {
  id: string;
  timestamp: string;
  subject: string;
  label: Label;
  spamProbability: number;
  logOdds: number;
  ngramRange: string;
}
