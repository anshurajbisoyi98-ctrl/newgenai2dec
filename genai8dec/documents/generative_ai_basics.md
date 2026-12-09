# Generative AI: A Practical Overview

Generative artificial intelligence (generative AI) is a family of computer
systems that creates new content, such as text, images, audio, video, or code.
It learns patterns from examples during training and uses those patterns to
produce an output from a prompt. A generated answer is not automatically
verified just because it sounds fluent.

## Large language models

A large language model (LLM) is trained to work with language. It generates
text by predicting likely next tokens from the prompt and the text it has
already produced. A token can be a whole word, part of a word, or punctuation.
Many LLMs can also follow instructions, summarize, classify, and answer
questions.

Training and inference are different stages. During training, a model learns
statistical patterns from a training dataset. During inference, the trained
model processes a prompt and generates an output. A normal chat request is
inference; it does not, by itself, retrain the model.

## Prompts and context

A prompt is the input and instructions given to a generative AI system. A
useful prompt states the goal, gives relevant context, defines constraints, and
specifies the desired format. For example, asking for "three bullet points for
a non-technical audience" gives clearer constraints than asking only "explain
this."

The model's context is the information available to it for a particular
request, such as the current prompt, conversation history, and any supplied
documents. Context is not the same as the model's training data. If important
information is missing from the prompt and supplied context, the model may not
know it.

## Retrieval-augmented generation

Retrieval-augmented generation (RAG) combines document search with a
generative model:

1. Load documents and divide their text into smaller passages.
2. Convert the passages into numerical embeddings that represent their meaning.
3. Embed the user's question and retrieve passages with similar embeddings.
4. Give the question and retrieved passages to the language model to generate
   an answer.

RAG can make answers more relevant to a supplied document collection and can
help identify which passages support an answer. It does not guarantee that the
retrieved passages are complete, current, or correct. The result depends on
document quality, chunking, retrieval, and the model's response.

## Limitations and responsible use

Generative AI can produce incorrect or outdated statements, omit important
qualifications, or misunderstand a request. Review important outputs against
reliable sources, especially before using them for medical, legal, financial,
or safety decisions.

Do not submit confidential, personal, or otherwise sensitive information to an
AI service unless you are authorized to do so and understand the service's
data-handling rules. Minimize the information shared and follow your
organization's policies.

For a document-grounded answer, ask a focused question and check the cited
passages yourself. If the supplied documents do not contain the answer, a
careful system should say so instead of presenting a guess as a fact.
