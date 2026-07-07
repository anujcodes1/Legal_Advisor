import { Pinecone } from "@pinecone-database/pinecone";
import { EMBEDDING_DIMENSIONS } from "./embeddingService.js";

// ─── Configuration ────────────────────────────────────────────────────────────

const PINECONE_API_KEY = process.env.PINECONE_API_KEY;
const PINECONE_INDEX_NAME = process.env.PINECONE_INDEX_NAME || "vakilai-legal-docs";

if (!PINECONE_API_KEY) {
  console.error("FATAL: PINECONE_API_KEY is not set in environment.");
  process.exit(1);
}

const pinecone = new Pinecone({ apiKey: PINECONE_API_KEY });

// Cached index handle — resolved once on first use via describeIndex (which
// gives us the explicit host), then reused for every subsequent operation.
// Targeting by host rather than by name avoids an extra lookup on every
// single upsert/query call.
let cachedIndex = null;

// ─── Custom Error ─────────────────────────────────────────────────────────────

export class PineconeError extends Error {
  constructor(message, code, isRetryable = false) {
    super(message);
    this.name = "PineconeError";
    this.code = code;
    this.isRetryable = isRetryable;
  }
}

// ─── Get or Create the Index Handle ────────────────────────────────────────────

const getIndex = async () => {
  if (cachedIndex) return cachedIndex;

  try {
    const indexModel = await pinecone.describeIndex(PINECONE_INDEX_NAME);

    if (indexModel.dimension !== EMBEDDING_DIMENSIONS) {
      throw new PineconeError(
        `Pinecone index "${PINECONE_INDEX_NAME}" has dimension ${indexModel.dimension}, ` +
        `but the embedding model produces ${EMBEDDING_DIMENSIONS}-dimensional vectors. ` +
        `These must match exactly.`,
        "DIMENSION_MISMATCH",
        false
      );
    }

    cachedIndex = pinecone.index({ host: indexModel.host });
    return cachedIndex;
  } catch (error) {
    if (error instanceof PineconeError) throw error;

    throw new PineconeError(
      `Failed to connect to Pinecone index "${PINECONE_INDEX_NAME}": ${error.message}`,
      "INDEX_CONNECTION_FAILED",
      true
    );
  }
};

// ─── Namespace Naming Conventions ──────────────────────────────────────────────
// Centralising the naming scheme here means every other file in the
// pipeline calls these helpers instead of hand-building namespace strings
// — a single place to change the convention if it ever needs to evolve,
// and zero risk of a typo'd namespace silently creating data isolation
// gaps elsewhere in the codebase.

export const userNamespace = (userId) => `user_${userId}`;

export const kbNamespace = (categorySlug) => `kb_${categorySlug}`;

// ─── Upsert Chunks into a Namespace ────────────────────────────────────────────
// Takes an array of embedded chunks (text + embedding + metadata) and
// writes them into the specified namespace. Pinecone's upsert is
// idempotent on vector ID — re-upserting the same chunkId overwrites
// the previous version, which is exactly the behaviour we want for
// document re-processing.

export const upsertChunks = async (chunks, namespace) => {
  if (!Array.isArray(chunks) || chunks.length === 0) return { upsertedCount: 0 };

  const index = await getIndex();

  // Pinecone metadata has practical size limits and does not support
  // arbitrarily nested objects — we flatten to the specific fields the
  // retrieval layer actually needs, and truncate text to stay well
  // under Pinecone's per-vector metadata size ceiling.
  const records = chunks.map((chunk) => ({
    id: chunk.chunkId,
    values: chunk.embedding,
    metadata: {
      documentId: chunk.documentId,
      chunkIndex: chunk.chunkIndex,
      text: truncateForMetadata(chunk.text, 2000),
      heading: chunk.heading || "",
      headingType: chunk.headingType || "",
      wordCount: chunk.wordCount,
      fileName: chunk.fileName || "",
    },
  }));

  // Pinecone recommends upserting in batches of up to ~100 records per
  // call for reliable throughput — chunk the records array accordingly
  // rather than sending an entire document's chunks in one call.
  const UPSERT_BATCH_SIZE = 100;
  let totalUpserted = 0;

  for (let i = 0; i < records.length; i += UPSERT_BATCH_SIZE) {
    const batch = records.slice(i, i + UPSERT_BATCH_SIZE);

    try {
      await index.upsert({ namespace, records: batch });
      totalUpserted += batch.length;
    } catch (error) {
      throw mapPineconeError(error, "upsert");
    }
  }

  return { upsertedCount: totalUpserted };
};

// ─── Query a Namespace for Similar Vectors ─────────────────────────────────────

export const queryNamespace = async (queryEmbedding, namespace, options = {}) => {
  const { topK = 8, filter = null, includeMetadata = true } = options;

  const index = await getIndex();

  try {
    const result = await index.query({
      namespace,
      vector: queryEmbedding,
      topK,
      includeMetadata,
      ...(filter ? { filter } : {}),
    });

    return (result.matches || []).map((match) => ({
      id: match.id,
      score: match.score,
      metadata: match.metadata || {},
      namespace,
    }));
  } catch (error) {
    // A namespace that has never been written to does not exist yet in
    // Pinecone — querying it is not an error condition, it just means
    // "no results", which is exactly what a new user with no documents
    // or an as-yet-unpopulated KB category should see.
    if (isNamespaceNotFoundError(error)) {
      return [];
    }

    throw mapPineconeError(error, "query");
  }
};

// ─── Delete All Vectors for a Document ─────────────────────────────────────────
// Called when a document is permanently purged (after the soft-delete
// grace period from the Upload module) — removes every chunk belonging
// to that document from its namespace via a metadata filter, rather than
// requiring the caller to track and pass every individual chunk ID.

export const deleteDocumentVectors = async (documentId, namespace) => {
  const index = await getIndex();

  try {
    await index.deleteMany({
      namespace,
      filter: { documentId: { $eq: documentId } },
    });
    return { success: true };
  } catch (error) {
    if (isNamespaceNotFoundError(error)) {
      return { success: true }; // nothing to delete — not an error
    }
    throw mapPineconeError(error, "delete");
  }
};

// ─── Delete an Entire Namespace ─────────────────────────────────────────────────
// Used when a user account is deleted entirely (right-to-erasure / DPDP Act
// compliance) — removes every document they ever uploaded in one call,
// rather than iterating per-document.

export const deleteUserNamespace = async (userId) => {
  const index = await getIndex();
  const namespace = userNamespace(userId);

  try {
    await index.deleteNamespace(namespace);
    return { success: true };
  } catch (error) {
    if (isNamespaceNotFoundError(error)) {
      return { success: true };
    }
    throw mapPineconeError(error, "deleteNamespace");
  }
};

// ─── Helpers ─────────────────────────────────────────────────────────────────

const truncateForMetadata = (text, maxLength) => {
  if (text.length <= maxLength) return text;
  return text.slice(0, maxLength - 1).trim() + "…";
};

const isNamespaceNotFoundError = (error) => {
  const message = error?.message?.toLowerCase() || "";
  return message.includes("namespace not found") || error?.status === 404;
};

const mapPineconeError = (error, operation) => {
  const status = error?.status;

  if (status === 429) {
    return new PineconeError(
      `Pinecone rate limit reached during ${operation}.`,
      "RATE_LIMITED",
      true
    );
  }

  if (status >= 500) {
    return new PineconeError(
      `Pinecone server error during ${operation}: ${error.message}`,
      "API_SERVER_ERROR",
      true
    );
  }

  if (status === 401 || status === 403) {
    console.error("FATAL: Pinecone API authentication failed. Check PINECONE_API_KEY.");
    return new PineconeError("Pinecone API authentication failed.", "AUTH_ERROR", false);
  }

  if (!status) {
    return new PineconeError(
      `Network error during Pinecone ${operation}: ${error.message}`,
      "NETWORK_ERROR",
      true
    );
  }

  return new PineconeError(
    `Unexpected Pinecone error during ${operation}: ${error.message}`,
    "UNKNOWN_ERROR",
    true
  );
};
