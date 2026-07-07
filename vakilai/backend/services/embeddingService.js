import Groq from "groq-sdk";

// ─── Configuration ────────────────────────────────────────────────────────────

const GROQ_API_KEY = process.env.GROQ_API_KEY;

if (!GROQ_API_KEY) {
  console.error("FATAL: GROQ_API_KEY is not set in environment.");
  process.exit(1);
}

const groq = new Groq({
  apiKey: GROQ_API_KEY,
  maxRetries: 2,
  timeout: 30 * 1000,
});

const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL || "llama-3.1-8b-instant";
const EMBEDDING_DIMENSIONS = 1536; // fixed for text-embedding-3-small — must match the Pinecone index dimension

// OpenAI's hard limits for this model family: max 2048 inputs per request,
// and max 300,000 tokens summed across all inputs in one request. We batch
// well under both ceilings to leave headroom for token-count estimation error.
const MAX_INPUTS_PER_BATCH = 100;
const MAX_TOKENS_PER_BATCH = 150000; // conservative — half the hard ceiling

// ─── Custom Error ─────────────────────────────────────────────────────────────

export class EmbeddingError extends Error {
  constructor(message, code, isRetryable = false) {
    super(message);
    this.name = "EmbeddingError";
    this.code = code;
    this.isRetryable = isRetryable;
  }
}

// ─── Rough Token Estimator ────────────────────────────────────────────────────
// A precise tiktoken count would be more accurate, but for batching purposes
// a conservative word-based estimate (English averages ~1.3 tokens/word,
// we use 2 for safety margin given embedded legal terminology and Hindi/
// Indic-script content tends to tokenize less efficiently than English)
// is sufficient — we only need to stay safely under the hard ceiling,
// not hit an exact count.

const estimateTokens = (text) => {
  const wordCount = text.split(/\s+/).filter(Boolean).length;
  return Math.ceil(wordCount * 2);
};

// ─── Generate Embeddings for a Batch of Chunks ─────────────────────────────────
// Takes an array of chunk objects (from chunkingService.js, each with a
// `text` field) and returns the same chunks with an `embedding` field
// added. Internally splits into sub-batches respecting both the input-count
// and token-count ceilings, and embeds each sub-batch sequentially to
// avoid bursting past OpenAI's per-minute rate limit.

export const generateEmbeddings = async (chunks) => {
  if (!Array.isArray(chunks) || chunks.length === 0) {
    return [];
  }

  const batches = splitIntoBatches(chunks);
  const embeddedChunks = [];

  for (const batch of batches) {
    const batchResults = await embedBatch(batch);
    embeddedChunks.push(...batchResults);
  }

  return embeddedChunks;
};

// ─── Split Chunks into Safe Batches ─────────────────────────────────────────────

const splitIntoBatches = (chunks) => {
  const batches = [];
  let currentBatch = [];
  let currentTokenEstimate = 0;

  for (const chunk of chunks) {
    const chunkTokens = estimateTokens(chunk.text);

    const wouldExceedLimits =
      currentBatch.length >= MAX_INPUTS_PER_BATCH ||
      currentTokenEstimate + chunkTokens > MAX_TOKENS_PER_BATCH;

    if (wouldExceedLimits && currentBatch.length > 0) {
      batches.push(currentBatch);
      currentBatch = [];
      currentTokenEstimate = 0;
    }

    currentBatch.push(chunk);
    currentTokenEstimate += chunkTokens;
  }

  if (currentBatch.length > 0) {
    batches.push(currentBatch);
  }

  return batches;
};

// ─── Embed a Single Batch ───────────────────────────────────────────────────────

const embedBatch = async (batch) => {
  try {
    const response = await groq.embeddings.create({
      model: EMBEDDING_MODEL,
      input: batch.map((chunk) => chunk.text),
      dimensions: EMBEDDING_DIMENSIONS,
      encoding_format: "float",
    });

    // OpenAI guarantees response.data is ordered identically to the input
    // array, so we can zip results back onto chunks by index rather than
    // needing to match on content.
    return batch.map((chunk, i) => ({
      ...chunk,
      embedding: response.data[i].embedding,
      embeddingModel: EMBEDDING_MODEL,
      embeddingDimensions: EMBEDDING_DIMENSIONS,
    }));
  } catch (error) {
    throw mapEmbeddingError(error, batch.length);
  }
};

// ─── Generate a Single Query Embedding ─────────────────────────────────────────
// Used by retrievalService.js to embed an incoming user question. Kept as
// a separate function (rather than calling generateEmbeddings with a
// one-item array) because query embedding is on the hot path of every
// chat message and benefits from being a direct, minimal call without
// the batching machinery designed for bulk document ingestion.

export const generateQueryEmbedding = async (queryText) => {
  if (!queryText || queryText.trim().length === 0) {
    throw new EmbeddingError("Cannot embed empty query text.", "EMPTY_QUERY", false);
  }

  try {
    const response = await groq.embeddings.create({
      model: EMBEDDING_MODEL,
      input: queryText,
      dimensions: EMBEDDING_DIMENSIONS,
      encoding_format: "float",
    });

    return response.data[0].embedding;
  } catch (error) {
    throw mapEmbeddingError(error, 1);
  }
};

// ─── Map OpenAI SDK Errors ──────────────────────────────────────────────────────

const mapEmbeddingError = (error, batchSize) => {
  const status = error?.status;

  if (status === 429) {
    return new EmbeddingError(
      `OpenAI rate limit reached while embedding batch of ${batchSize}.`,
      "RATE_LIMITED",
      true
    );
  }

  if (status >= 500) {
    return new EmbeddingError(
      `OpenAI server error during embedding: ${error.message}`,
      "API_SERVER_ERROR",
      true
    );
  }

  if (status === 400) {
    // Usually means a single input in the batch exceeded the per-input
    // token limit (8192 tokens) — not retryable without first reducing
    // the offending chunk's size, which this layer cannot do automatically.
    return new EmbeddingError(
      `Invalid embedding request (likely a chunk exceeds the token limit): ${error.message}`,
      "INVALID_INPUT",
      false
    );
  }

  if (status === 401) {
    console.error("FATAL: OpenAI API authentication failed. Check OPENAI_API_KEY.");
    return new EmbeddingError("OpenAI API authentication failed.", "AUTH_ERROR", false);
  }

  if (!status) {
    return new EmbeddingError(
      `Network error calling OpenAI embeddings API: ${error.message}`,
      "NETWORK_ERROR",
      true
    );
  }

  return new EmbeddingError(`Unexpected embedding error: ${error.message}`, "UNKNOWN_ERROR", true);
};

export { EMBEDDING_MODEL, EMBEDDING_DIMENSIONS };
