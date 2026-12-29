package org.gsio.kkt.runtime

import org.gsio.kkt.OpenAiRerankDocument
import org.gsio.kkt.OpenAiRerankRequest
import org.gsio.kkt.OpenAiRerankResult

/**
 * Official Qwen3-Reranker judge prompt. Document-only truncation and p(yes) scoring run in the
 * backends with the model's tokenizer; see kernels/rerank/rerank.h, which matches [SUFFIX].
 */
internal object Qwen3Rerank {
    const val DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

    const val PREFIX =
        "<|im_start|>system\n" +
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. " +
            "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n" +
            "<|im_start|>user\n"

    const val SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    /** Formats one query/document pair exactly as the model card's Transformers example does. */
    fun composePrompt(
        query: String,
        document: String,
        instruction: String? = null,
    ): String {
        val task = instruction?.takeIf { it.isNotBlank() } ?: DEFAULT_INSTRUCTION
        return "$PREFIX<Instruct>: $task\n<Query>: $query\n<Document>: $document$SUFFIX"
    }
}

internal fun validateRerankRequest(request: OpenAiRerankRequest) {
    require(request.query.isNotBlank()) { "query must not be blank" }
    require(request.documents.isNotEmpty()) { "documents must not be empty" }
    request.topN?.let { require(it > 0) { "top_n must be a positive integer" } }
}

/** Sorts scores from most to least relevant, keeps input order on ties, and applies `top_n`. */
internal fun rankRerankResults(
    request: OpenAiRerankRequest,
    scores: List<Float>,
): List<OpenAiRerankResult> {
    check(scores.size == request.documents.size) {
        "Expected ${request.documents.size} rerank scores, received ${scores.size}"
    }
    check(scores.all { it in 0f..1f }) { "Rerank scores must be probabilities in [0, 1]" }
    return scores
        .withIndex()
        .sortedByDescending { it.value }
        .take(request.topN ?: scores.size)
        .map { (index, score) ->
            OpenAiRerankResult(
                index = index,
                relevanceScore = score,
                document = if (request.returnDocuments) OpenAiRerankDocument(request.documents[index]) else null,
            )
        }
}
