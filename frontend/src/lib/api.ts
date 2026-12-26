import type {
  BatchResultItem,
  DatasetResponse,
  DatasetSummary,
  Label,
  ModelConfig,
  ModelMetrics,
  NgramComparisonRow,
  PredictionResult,
  SampleEmail,
  TopNgramsResponse,
} from '../types/api';

const API_BASE = '/api';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { error?: string };
      if (payload.error) message = payload.error;
    } catch {
      // keep fallback message
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export const api = {
  getMetrics(): Promise<ModelMetrics> {
    return request<ModelMetrics>('/metrics');
  },

  async getSamples(): Promise<SampleEmail[]> {
    const data = await request<{ samples: SampleEmail[] }>('/samples');
    return data.samples;
  },

  predict(subject: string, body: string): Promise<PredictionResult> {
    return request<PredictionResult>('/predict', {
      method: 'POST',
      body: JSON.stringify({ subject, body }),
    });
  },

  async predictBatch(
    emails: Array<{ subject: string; body: string }>,
  ): Promise<BatchResultItem[]> {
    const data = await request<{ results: BatchResultItem[] }>('/batch', {
      method: 'POST',
      body: JSON.stringify({ emails }),
    });
    return data.results;
  },

  train(config: Partial<ModelConfig>): Promise<ModelMetrics> {
    return request<ModelMetrics>('/train', {
      method: 'POST',
      body: JSON.stringify(config),
    });
  },

  async compareNgrams(): Promise<NgramComparisonRow[]> {
    const data = await request<{ results: NgramComparisonRow[] }>('/compare');
    return data.results;
  },

  getTopNgrams(params?: {
    limit?: number;
    order?: number | null;
    q?: string;
  }): Promise<TopNgramsResponse> {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set('limit', String(params.limit));
    if (params?.order) qs.set('order', String(params.order));
    if (params?.q) qs.set('q', params.q);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request<TopNgramsResponse>(`/ngrams${suffix}`);
  },

  getDataset(params?: { label?: string; q?: string }): Promise<DatasetResponse> {
    const qs = new URLSearchParams();
    if (params?.label) qs.set('label', params.label);
    if (params?.q) qs.set('q', params.q);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request<DatasetResponse>(`/dataset${suffix}`);
  },

  addTrainingEmail(input: {
    label: Label;
    subject: string;
    body: string;
  }): Promise<{ metrics: ModelMetrics; summary: DatasetSummary }> {
    return request<{ metrics: ModelMetrics; summary: DatasetSummary }>(
      '/dataset/add',
      {
        method: 'POST',
        body: JSON.stringify(input),
      },
    );
  },
};
