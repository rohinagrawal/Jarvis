# Jarvis Visual Companion to LEARN.md

Diagrams, memory hooks and links to videos and interactive tools for each section of `LEARN.md`. Read the section in `LEARN.md` first, then use the matching diagram here to fix the shape in your head.

**Why a separate file:** `LEARN.md` is also Jarvis's retrieval corpus. Mermaid code inside it would be chunked and embedded as if it were prose, which adds noise to retrieval. Keeping the visuals here keeps the corpus clean. (If you'd rather have them inline, the chunker would first need to strip ```` ```mermaid ```` blocks: a small Phase 1 extension you'd write yourself.)

**How to view:** GitHub renders the diagrams automatically. In VS Code or PyCharm, install a Mermaid preview plugin. To edit one, paste it into <https://mermaid.live>.

**How to use for memory:** cover the diagram, redraw it from memory on paper, then compare. Each section ends with a **Remember it as** line: say it out loud before an interview.

---

## Watch and play (best visual explainers)

| What | Type | Best for |
|---|---|---|
| [3Blue1Brown: Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M) | Video | 1.1, building intuition from scratch |
| [3Blue1Brown: Attention in transformers, step by step](https://www.youtube.com/watch?v=eMlx5fFNoYc) | Video | 1.1, what Q, K and V actually do |
| [Karpathy: Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) | Video (1 hr talk) | Layer 1 overview, including security |
| [Karpathy: Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | Video, code | 1.4 tokeniser bias, why maths and Hindi are hard |
| [Karpathy: Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Video, code | 1.1 in depth (optional, long) |
| [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) | Interactive | 1.1 and 1.4: type text, move the temperature slider |
| [LLM Visualization (bbycroft)](https://bbycroft.net/llm) | Interactive 3D | 1.1, every matrix in a small GPT |
| [Tiktokenizer](https://tiktokenizer.vercel.app/) | Interactive | 1.4: paste English vs Hindi and compare token counts |
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Illustrated article | 1.1 |
| [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) | Illustrated article | 2.2, what an embedding is |
| [Embedding Projector](https://projector.tensorflow.org/) | Interactive | 2.2: fly around a real embedding space |
| [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) | Interactive | 2.2: compare embedding models |
| [Hugging Face: Mixture of Experts explained](https://huggingface.co/blog/moe) | Illustrated article | 1.6 |
| [Lilian Weng: LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | Illustrated article | 4.1 |
| [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | Article with diagrams | 3.2 and 4.1, workflow vs agent patterns |
| [Simon Willison: prompt injection series](https://simonwillison.net/series/prompt-injection/) | Article series | 5.7 |
| [Qdrant concepts](https://qdrant.tech/documentation/concepts/) | Docs | 2.2, Phase 2 |
| [LangGraph docs](https://langchain-ai.github.io/langgraph/) | Docs | 3.2, Phase 5 |
| [Model Context Protocol](https://modelcontextprotocol.io/) | Docs | 3.4 |

All links were checked on 2026-12-13.

---

# Layer 1: Foundations

## 1.1 Transformers and LLMs

```mermaid
flowchart LR
    T["Text:<br/>'Jarvis is'"] --> TK["Tokeniser<br/>text → token IDs"]
    TK --> E["Embedding + position<br/>ID → vector"]
    E --> B["N transformer blocks<br/>attention → feed-forward"]
    B --> L["Logits<br/>one score per vocab token"]
    L --> S["Softmax + sampling"]
    S --> N["Next token:<br/>'a'"]
    N -. "append and repeat" .-> TK
```

```mermaid
flowchart LR
    X["Each token's vector"] --> Q["Query:<br/>what am I looking for?"]
    X --> K["Key:<br/>what do I contain?"]
    X --> V["Value:<br/>what do I pass on?"]
    Q --> D["Q · K for every earlier token<br/>= relevance scores"]
    K --> D
    D --> SM["Softmax → weights summing to 1"]
    SM --> W["Weighted sum of Values<br/>= context-aware vector"]
    V --> W
```

**Remember it as:** *a very large autocomplete that, for every word, asks every earlier word "are you relevant to me?" (Q·K) and blends in the answers (V).*

## 1.2 Prompt Engineering: the ReAct loop

```mermaid
flowchart LR
    Q(["User goal"]) --> TH["Thought:<br/>what do I need?"]
    TH --> A["Action:<br/>call a tool"]
    A --> O["Observation:<br/>tool result"]
    O --> TH
    TH -- "enough info" --> F(["Final answer"])
```

**Remember it as:** *Think, Do, Look, repeat.*

## 1.3 Context: budget and context rot

```mermaid
pie showData
    title "A 32K-token context budget (example)"
    "System prompt + tool schemas" : 3
    "Retrieved chunks" : 12
    "Conversation history" : 8
    "User question" : 1
    "Reserved for the answer" : 8
```

```mermaid
xychart-beta
    title "Lost in the middle (illustrative shape, not measured data)"
    x-axis "Where the key fact sits in the context" ["start", "25%", "middle", "75%", "end"]
    y-axis "Chance the model uses it" 0 --> 100
    line [85, 65, 50, 62, 80]
```

**Remember it as:** *context is a budget, not a bucket: what you put in the middle gets read least.*

## 1.4 Decoding controls: where each knob acts

```mermaid
flowchart LR
    L["Raw logits"] --> LB["+ logit bias<br/>ban or force token IDs"]
    LB --> T["÷ temperature T<br/>T<1 sharper, T>1 flatter"]
    T --> SM["Softmax<br/>→ probabilities"]
    SM --> P["top-k / top-p<br/>cut the long tail"]
    P --> S["Sample one token"]
```

```mermaid
xychart-beta
    title "Same sentence, more tokens outside English (illustrative)"
    x-axis ["English", "Hindi", "Tamil"]
    y-axis "Tokens for one sentence" 0 --> 60
    bar [12, 34, 48]
```

**Remember it as:** *Bias edits the scores, Temperature stretches them, top-p trims them, then we roll the dice.* For tokeniser bias, check the real counts yourself in [Tiktokenizer](https://tiktokenizer.vercel.app/).

## 1.5 Inference memory and long context

```mermaid
sequenceDiagram
    participant U as Request
    participant M as Model
    participant C as KV cache
    U->>M: Prefill: whole prompt in parallel
    M->>C: Store K and V for every prompt token
    Note over M: Time to first token ends here
    loop Decode, one token per step
        M->>C: Read all stored K and V
        M->>M: Compute only the new token
        M->>C: Append its K and V
    end
```

```mermaid
flowchart LR
    subgraph R1["Request 1"]
        P1["System prompt + tools<br/>(same for everyone)"] --> Q1["User A question"]
    end
    subgraph R2["Request 2"]
        P2["System prompt + tools<br/>(same for everyone)"] --> Q2["User B question"]
    end
    P1 -- "KV cache saved" --> CACHE[("Prefix cache")]
    CACHE -- "reused, prefill skipped" --> P2
```

```mermaid
flowchart LR
    subgraph W["Streaming window kept in memory"]
        S["Sink tokens<br/>(first few, always kept)"]
        RW["Most recent N tokens"]
    end
    OLD["Middle tokens"] -. "evicted" .-> X["dropped"]
```

```mermaid
flowchart LR
    G1["GPU 1<br/>query block 1"] -- "pass K/V block" --> G2["GPU 2<br/>query block 2"]
    G2 -- "pass K/V block" --> G3["GPU 3<br/>query block 3"]
    G3 -- "pass K/V block" --> G4["GPU 4<br/>query block 4"]
    G4 -- "pass K/V block" --> G1
```

**Remember it as:**
- *KV cache* = don't re-read the whole book for every new word.
- *Prefix caching* = put the stable stuff first, so everyone shares one bookmark.
- *Attention sinks* = the first tokens are the lightning rod; never evict them.
- *Ring attention* = the sequence is too long for one GPU, so pass the K/V blocks around a ring.
- *RoPE scaling* = stretch the position "ruler" to fit a longer sequence than training saw.

## 1.6 Mixture of Experts

```mermaid
flowchart LR
    T["Token vector"] --> R{"Router"}
    R -- "0.7" --> E2["Expert 2"]
    R -- "0.3" --> E5["Expert 5"]
    R -. "not chosen" .-> E1["Expert 1"]
    R -. "not chosen" .-> E3["Experts 3, 4, 6, 7, 8"]
    E2 --> SUM["Weighted sum"]
    E5 --> SUM
    SUM --> O["Output vector"]
```

**Remember it as:** *a hospital with 8 specialists and a triage desk: every patient sees only 2, but you still pay rent for all 8 offices* (compute follows active parameters, memory follows total parameters).

---

# Layer 2: Retrieval and knowledge representation

## 2.1 Chunking: the algorithm in your Phase 1 code

```mermaid
flowchart TD
    A["LEARN.md"] --> B["Split on '## ' headings"]
    B --> C{"Section ≤ 300 words?"}
    C -- "yes" --> OUT["Emit chunk<br/>(heading + text)"]
    C -- "no" --> D["Pack paragraphs into a buffer<br/>budget = 300 − heading words"]
    D --> E{"Single paragraph<br/>bigger than budget?"}
    E -- "no" --> OUT
    E -- "yes" --> F["Word windows of size budget,<br/>step = budget − 100 overlap"]
    F --> G{"Last window adds<br/>≤ 50 new words?"}
    G -- "yes" --> H["Merge tail into previous chunk"]
    G -- "no" --> I["Keep as its own chunk"]
    H --> OUT2["Emit, from_token_cut = True"]
    I --> OUT2
```

```mermaid
flowchart LR
    S["Small chunks"] -- "precise retrieval,<br/>less context" --- M(("Chunk size"))
    M -- "more context,<br/>noisier retrieval" --- L["Large chunks"]
```

**Remember it as:** *split on structure first, size second, and cut words only as a last resort.*

## 2.2 Vector databases

```mermaid
flowchart LR
    subgraph Ingest["Write path (once)"]
        C["Chunk text"] --> EM["Embedding model"] --> V["768-dim vector"]
        V --> DB[("Qdrant<br/>vector + payload")]
    end
    subgraph Query["Read path (every question)"]
        Q["Question"] --> EM2["Same embedding model"] --> QV["Query vector"]
        QV --> ANN["ANN search (HNSW)"]
        DB --> ANN
        ANN --> TOP["Top-k nearest chunks"]
    end
```

```mermaid
flowchart LR
    Q["Query vector"] --> T["Top layer<br/>few nodes, long jumps"]
    T -- "closest found,<br/>drop down" --> M["Middle layer<br/>more nodes, medium hops"]
    M -- "closest found,<br/>drop down" --> B["Bottom layer<br/>every vector, short hops"]
    B --> R["Top-k nearest<br/>(approximate)"]
```

**Remember it as:** *HNSW is a motorway system: take the motorway close to the city, then the main roads, then walk the side streets.*

## 2.3 Reranking: two-stage retrieval

```mermaid
flowchart LR
    C[("Whole corpus<br/>millions")] --> R1["Stage 1: bi-encoder / hybrid<br/>fast, broad recall"]
    R1 --> S["Top ~50–100"]
    S --> R2["Stage 2: cross-encoder<br/>slow, precise, reads query + chunk together"]
    R2 --> F["Top ~3–5"]
    F --> LLM["LLM prompt"]
```

**Remember it as:** *the net, then the tweezers.*

## 2.4 Graph databases

```mermaid
flowchart LR
    P["Person: Rohin"] -- "WORKS_AT" --> C["Company: MakeMyTrip"]
    P -- "BUILDS" --> J["Project: Jarvis"]
    J -- "USES" --> Q["Tool: Qdrant"]
    J -- "USES" --> G["Model: Gemini"]
    C -- "IN_INDUSTRY" --> T["Travel"]
```

**Remember it as:** *vectors find things that are similar; graphs find things that are connected.*

## 2.5 RAG: pipeline and where it breaks

```mermaid
flowchart LR
    subgraph Ingestion
        D["Documents"] --> CH["Chunk"] --> EM["Embed"] --> ST[("Store")]
    end
    subgraph Answering
        Q["Question"] --> RET["Retrieve top-k"]
        ST --> RET
        RET --> PR["Build prompt<br/>question + chunks"]
        PR --> GEN["LLM generates<br/>with citations"]
    end
    X1["⚠ bad split loses meaning"] -.- CH
    X2["⚠ wording mismatch, wrong chunk"] -.- RET
    X3["⚠ ignores context, hallucinates"] -.- GEN
    classDef warn fill:#fde8e8,stroke:#c0392b,color:#7b241c
    class X1,X2,X3 warn
```

**Remember it as:** *open-book exam: chunking writes the index cards, retrieval picks the cards, generation writes the answer. Each step can fail on its own.*

## 2.6–2.7 GraphRAG, KAG and RAPTOR

```mermaid
flowchart BT
    C1["Chunk 1"] --> S1["Summary A"]
    C2["Chunk 2"] --> S1
    C3["Chunk 3"] --> S2["Summary B"]
    C4["Chunk 4"] --> S2
    S1 --> ROOT["Root summary<br/>(whole document)"]
    S2 --> ROOT
```

| | Retrieval unit | Good at |
|---|---|---|
| Plain RAG | Chunks | Specific facts |
| RAPTOR | Tree of chunk and summary nodes (above) | Both detail and "summarise the whole thing" |
| GraphRAG | Entities, relationships and community summaries | Connecting facts across documents |
| KAG | Formal knowledge structure plus logic | Precise reasoning over rules |

**Remember it as:** *RAPTOR zooms out, GraphRAG connects, KAG reasons.*

## 2.8 Agentic RAG

```mermaid
flowchart LR
    Q["Question"] --> D{"Need retrieval?"}
    D -- "no" --> A["Answer directly"]
    D -- "yes" --> R["Retrieve"]
    R --> G{"Chunks relevant?"}
    G -- "yes" --> A2["Answer with citations"]
    G -- "no" --> RW["Rewrite query"]
    RW --> R
```

**Remember it as:** *plain RAG always looks once; agentic RAG decides whether, where and how many times to look.*

## 2.9 Retrieval quality

```mermaid
quadrantChart
    title Retrieval accuracy gap
    x-axis "Wrong chunk retrieved" --> "Right chunk retrieved"
    y-axis "Wrong answer" --> "Right answer"
    quadrant-1 "Working"
    quadrant-2 "Lucky: model knew anyway"
    quadrant-3 "Retrieval failure"
    quadrant-4 "Generation failure: the gap"
```

```mermaid
flowchart LR
    Q["Short question"] --> L["LLM writes a<br/>hypothetical answer"]
    L --> E["Embed the fake answer"]
    E --> S["Search the vector DB"]
    S --> R["Real chunks that look<br/>like the fake answer"]
```

```mermaid
flowchart TB
    subgraph BI["Bi-encoder: 1 vector each"]
        q1["query → 1 vector"] --- d1["doc → 1 vector"]
    end
    subgraph COL["ColBERT: 1 vector per token"]
        q2["each query token"] -- "best match (MaxSim)" --> d2["any doc token"]
    end
    subgraph CROSS["Cross-encoder: read together"]
        q3["query + doc in one pass"] --> s3["score"]
    end
```

**Remember it as:**
- *Cosine trap* = "close in vector space" is not the same as "answers the question", and the scores have no fixed scale.
- *HyDE* = to find an answer, search with a fake answer, not the question.
- *ColBERT* = match word to word, not summary to summary: more precise than a bi-encoder, cheaper than a cross-encoder.

---

# Layer 3: Orchestration frameworks

## 3.1–3.2 LangChain chain vs LangGraph graph

```mermaid
flowchart LR
    A["Prompt"] --> B["LLM"] --> C["Parser"] --> D["Output"]
```

```mermaid
stateDiagram-v2
    [*] --> Agent
    Agent --> Tools: model asked for a tool
    Tools --> Agent: tool result added to state
    Agent --> Confirm: side-effect action
    Confirm --> Tools: human says yes
    Confirm --> Agent: human says no
    Agent --> [*]: final answer or step limit
```

**Remember it as:** *a chain is a pipe; a graph is a state machine that can loop.* The second diagram is roughly what your Phase 5 and Phase 7 Jarvis will look like.

## 3.4 MCP and A2A

```mermaid
flowchart LR
    subgraph Host["Host app (e.g. an IDE or Jarvis)"]
        LLM["LLM"] --- CL["MCP client"]
    end
    CL -- "tools, resources, prompts" --> S1["MCP server:<br/>GitHub"]
    CL --> S2["MCP server:<br/>Database"]
    CL --> S3["MCP server:<br/>Filesystem"]
    AG1["Agent A"] <-- "A2A: delegate a task" --> AG2["Agent B"]
```

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Any MCP server instance
    Note over C,S: Before 2026-07-28: initialize handshake, then a session ID on every call
    Note over C,S: After 2026-07-28: stateless, each request is self-contained
    C->>S: tools/call + protocol version + capabilities
    S-->>C: result
    C->>S: next request can go to a different instance
    S-->>C: result
```

**Remember it as:** *MCP is USB-C for tools (agent to tool); A2A is a phone line between agents (agent to agent).*

---

# Layer 4: Agentic AI

## 4.1 The agent loop and why it fails

```mermaid
flowchart TD
    G(["Goal"]) --> P["Plan / decide next step"]
    P --> A["Act: tool call"]
    A --> O["Observe result"]
    O --> M[("Memory / state")]
    M --> P
    P -- "done and verified" --> F(["Finish"])
    P -- "step limit hit" --> STOP(["Stop safely"])
```

```mermaid
mindmap
  root((Why agents fail))
    Loops
      Retrying a failing tool forever
      No step limit
    Tool misuse
      Right tool, wrong arguments
      Overlapping tool descriptions
    Compounding errors
      An early mistake poisons later steps
    Context bloat
      Every tool result appended
    No verification
      Claims done without checking
```

**Remember it as:** *a chatbot answers; an agent loops. Every loop needs a brake (step limit) and a checker (verification).*

## 4.2 Speculative decoding and Medusa

```mermaid
sequenceDiagram
    participant D as Small draft model
    participant T as Big target model
    D->>D: Guess 4 tokens quickly: "the cat sat on"
    D->>T: Propose all 4
    T->>T: Check all 4 in ONE forward pass
    T-->>D: Accept "the cat sat", reject "on", emit own token
    Note over D,T: 3 tokens accepted + 1 corrected = 4 tokens for about the cost of 1 big pass
```

```mermaid
flowchart LR
    B["Base model<br/>final hidden state"] --> H0["Normal head:<br/>token t+1"]
    B --> H1["Medusa head 1:<br/>token t+2"]
    B --> H2["Medusa head 2:<br/>token t+3"]
    H0 --> V["Base model verifies<br/>the candidate tree in one pass"]
    H1 --> V
    H2 --> V
```

**Remember it as:** *the intern drafts, the senior signs off in one read.* Medusa = the senior grows extra hands and drafts for themselves.

---

# Layer 5: Production concerns

## 5.1 Hallucination mitigations

```mermaid
mindmap
  root((Reduce hallucination))
    Ground it
      RAG with citations
      Answer only from context
    Let it abstain
      Allow I do not know
      Calibrated thresholds
    Verify it
      Check claims against sources
      Tools for maths and lookups
    Constrain it
      Structured output schemas
      Lower temperature for facts
    Measure it
      Faithfulness evals
      Production sampling
```

**Remember it as:** *Ground, Abstain, Verify, Constrain, Measure.*

## 5.2 Improving model performance

```mermaid
flowchart TD
    S{"What is actually wrong?"} -- "format or instructions" --> P["Prompt engineering<br/>(try first, cheapest)"]
    S -- "missing or outdated facts" --> R["RAG"]
    S -- "style or behaviour at scale,<br/>prompting has plateaued" --> F["Fine-tuning / LoRA"]
    S -- "too slow or expensive" --> RT["Model routing,<br/>caching"]
    S -- "don't know yet" --> E["Build an eval set first"]
```

**Remember it as:** *prompt before RAG, RAG before fine-tuning, and evals before all of them. Fine-tuning teaches behaviour, not facts.*

## 5.3 Deploying a GenAI application

```mermaid
flowchart LR
    U["User"] --> GW["API gateway<br/>auth, rate limit"]
    GW --> APP["App service<br/>streaming responses"]
    APP --> IG["Input guardrail"]
    IG --> ORCH["RAG / agent"]
    ORCH --> VDB[("Vector DB")]
    ORCH --> CACHE[("Response + prompt cache")]
    ORCH --> P1["LLM provider A"]
    ORCH -. "failover" .-> P2["LLM provider B"]
    ORCH --> OG["Output guardrail"]
    OG --> APP
    ORCH -. "traces, cost, latency" .-> OBS["Observability"]
```

**Remember it as:** *treat the LLM like a slow, flaky, expensive third-party API whose output is untrusted.*

## 5.4 VAD in a voice agent

```mermaid
flowchart LR
    MIC["Audio stream"] --> VAD{"VAD:<br/>speech or silence?"}
    VAD -- "speech" --> STT["Speech to text"]
    VAD -- "silence long enough<br/>= end of turn" --> LLM["LLM"]
    STT --> LLM
    LLM --> TTS["Text to speech"] --> SPK["Speaker"]
```

**Remember it as:** *VAD decides when the user has finished talking: too eager interrupts, too cautious lags.*

## 5.5 Temporal knowledge graphs

```mermaid
flowchart LR
    U["User"] -- "WORKS_AT<br/>valid 2022 → 2025<br/>(invalidated, not deleted)" --> A["Company A"]
    U -- "WORKS_AT<br/>valid 2025 → now" --> B["Company B"]
```

**Remember it as:** *don't overwrite facts, close them: every edge has a start and an end date.*

## 5.6–5.7 Guardrails, injection and privacy

```mermaid
flowchart LR
    IN["User input"] --> G1["Input guard<br/>scope, injection classifier,<br/>PII redaction"]
    G1 --> LLM["LLM"]
    DOCS["Retrieved docs,<br/>tool results"] --> G2["Classify untrusted content"]
    G2 --> LLM
    LLM --> G3["Output guard<br/>schema, PII leak, policy"]
    G3 --> ACT{"Side-effect action?"}
    ACT -- "yes" --> H["Human confirmation"]
    ACT -- "no" --> OUT["Response"]
    H --> OUT
```

```mermaid
mindmap
  root((Prompt injection types))
    Direct
      User types ignore previous instructions
    Indirect
      Hidden in a retrieved doc, web page or email
    Stored
      Saved in memory or a knowledge base, fires later
    Tool poisoning
      Hidden in a tool or MCP description
    Exfiltration
      Leaks data through a rendered image URL
    Obfuscated
      Encoded, split or built over many turns
    Multimodal
      Hidden in an image or audio
```

```mermaid
sequenceDiagram
    participant A as Your app
    participant R as Redactor
    participant L as Third-party LLM
    A->>R: "Call Priya on 98xxxxxx12"
    R->>R: Detect PII, keep mapping on your side
    R->>L: "Call [NAME_1] on [PHONE_1]"
    L-->>R: "I will call [NAME_1] now"
    R-->>A: Restore: "I will call Priya now"
```

**Remember it as:**
- *Direct injection comes from the user; indirect comes through the data.* Indirect is the RAG risk.
- *The classifier is a smoke detector, not a fire wall:* least privilege and human gates are the walls.
- *Differential privacy* = add just enough noise that no single person's presence can be detected.

## 5.8 Calibration and conformal prediction

```mermaid
xychart-beta
    title "Reliability diagram (illustrative): overconfident model"
    x-axis "Stated confidence" ["50%", "60%", "70%", "80%", "90%", "99%"]
    y-axis "Actual accuracy %" 0 --> 100
    line [50, 60, 70, 80, 90, 99]
    line [45, 48, 55, 60, 66, 72]
```

The straight line is perfect calibration; the lower line is a typical overconfident model. The gap is the calibration error.

```mermaid
flowchart LR
    CAL["Labelled calibration set"] --> SC["Score how 'unusual'<br/>each true answer looks"]
    SC --> TH["Pick threshold at the<br/>90th percentile"]
    NEW["New question"] --> SET["Return every answer<br/>under the threshold"]
    TH --> SET
    SET --> G["Contains the right answer<br/>≥ 90% of the time"]
```

**Remember it as:** *calibration asks "does 80% sure mean 80% right?"; conformal prediction says "here's a short list that's right 9 times out of 10", and a longer list means more doubt.*

## 5.9 Canary deployments for prompts

```mermaid
flowchart LR
    T["Traffic"] --> SPL{"Split"}
    SPL -- "95%" --> V1["Prompt v1 (stable)"]
    SPL -- "5%" --> V2["Prompt v2 (canary)"]
    V1 --> M["Compare: eval scores, refusals,<br/>cost, latency, feedback"]
    V2 --> M
    M -- "v2 as good or better" --> UP["Ramp up v2"]
    M -- "v2 worse" --> RB["Roll back to v1"]
```

**Remember it as:** *a prompt change is a deploy: version it, canary it, be ready to roll back.*

## 5.10 Distributed-systems patterns

```mermaid
flowchart LR
    REQ["Incoming requests"] --> Q[["Bounded queue<br/>max 100"]]
    Q --> W["Workers<br/>within LLM rate limit"]
    W --> LLM["LLM API"]
    Q -- "full" --> R429["Reject fast: 429 / retry later"]
```

```mermaid
flowchart LR
    subgraph P1["Pool A: chat (20 connections)"]
        C["Chat requests"]
    end
    subgraph P2["Pool B: batch ingestion (5 connections)"]
        B["Re-embedding job"]
    end
    C --> LLM["LLM / embedding API"]
    B --> LLM
```

```mermaid
sequenceDiagram
    participant O as Booking saga
    participant F as Flight
    participant H as Hotel
    participant P as Payment
    O->>F: Reserve flight
    F-->>O: OK
    O->>H: Reserve hotel
    H-->>O: OK
    O->>P: Charge card
    P-->>O: FAILED
    O->>H: Compensate: cancel hotel
    O->>F: Compensate: cancel flight
```

```mermaid
flowchart LR
    subgraph W["Command side (write)"]
        I["Ingest LEARN.md"] --> CH["Chunk + embed"] --> UP["Upsert"]
    end
    subgraph R["Query side (read)"]
        Q["Question"] --> S["Search"] --> A["Answer"]
    end
    UP --> DB[("Qdrant")]
    DB --> S
```

**Remember it as:**
- *Back-pressure* = a full queue says "slow down" instead of drowning.
- *Bulkhead* = a ship's compartments: one flooded pool can't sink the others.
- *Saga* = no global transaction, so every step has an undo (your MakeMyTrip booking flows).
- *CQRS* = writes and reads take different roads (Jarvis: ingestion vs answering).

## 5.11 Evals, guardrails and observability

```mermaid
flowchart TD
    E["EVALS<br/>before release:<br/>is it good enough?"] --> G["GUARDRAILS<br/>at runtime:<br/>allow this one request?"]
    G --> O["OBSERVABILITY<br/>after the fact:<br/>what happened and why?"]
    O -- "failures become new test cases" --> E
```

```mermaid
flowchart LR
    PR["Every pull request<br/>deterministic checks<br/>seconds"] --> NI["Nightly / pre-release<br/>LLM-as-judge regression<br/>minutes"]
    NI --> ON["Production<br/>online evals on 5–10% sample<br/>continuous"]
```

```mermaid
flowchart TD
    T["Trace: one user question<br/>total 2.4 s, $0.003"] --> S1["Span: rewrite query<br/>LLM, 0.3 s"]
    T --> S2["Span: retrieve<br/>chunk IDs + scores, 0.2 s"]
    T --> S3["Span: rerank<br/>0.4 s"]
    T --> S4["Span: generate<br/>prompt v3, tokens in/out, 1.5 s"]
    T --> S5["Guardrail decision<br/>+ user feedback"]
```

**Remember it as:** *Evals = the exam before shipping. Guardrails = the bouncer at the door. Observability = the CCTV footage. Production failures feed back into the exam.*

---

# Layer 6: The meta-skill

## 6.1 Harness engineering

```mermaid
flowchart LR
    subgraph H["The harness"]
        subgraph SB["Sandbox"]
            AI["AI agent / model"]
        end
        V["Verification<br/>tests, schema checks"]
        HC["Human checkpoint<br/>for costly actions"]
        OB["Tracing + logs"]
        RB["Rollback"]
    end
    AI --> V --> HC --> PROD["Production"]
    AI -.-> OB
    PROD -.-> RB
```

**Remember it as:** *the more capable the model, the stronger the harness: capability without a harness is a liability.*

## 6.2 AI debugging in a legacy repo

```mermaid
flowchart LR
    R["Reproduce<br/>failing test"] --> L["Locate<br/>AI-assisted search,<br/>stack trace"]
    L --> H["Hypothesise<br/>AI suggests causes"]
    H --> P["Smallest patch"]
    P --> V{"Tests pass?<br/>(not the AI's word)"}
    V -- "no" --> H
    V -- "yes" --> M["Review + merge"]
```

**Remember it as:** *Reproduce, Locate, Hypothesise, Patch small, Verify with tests.*

## 6.3 AI system design

```mermaid
flowchart LR
    Y1["You: requirements<br/>and constraints"] --> A1["AI: list options<br/>and trade-offs"]
    A1 --> Y2["You: pick a direction"]
    Y2 --> A2["AI: draft interfaces"]
    A2 --> A3["AI: attack the design<br/>edge cases, failure modes"]
    A3 --> Y3["You: final decision<br/>(team, cost, scale context)"]
```

**Remember it as:** *AI gives breadth and attacks the design; you own the decision because only you have the context.*

## 6.4 Shipping with AI without hallucinating production down

```mermaid
quadrantChart
    title How much to verify AI output
    x-axis "Easy to undo" --> "Hard to undo"
    y-axis "Low blast radius" --> "High blast radius"
    quadrant-1 "Full gates + human sign-off"
    quadrant-2 "Review + staged rollout"
    quadrant-3 "Light check"
    quadrant-4 "Tests + careful review"
    "Rename variable": [0.15, 0.1]
    "Prompt tweak": [0.3, 0.6]
    "DB migration": [0.85, 0.8]
    "Auth logic change": [0.75, 0.9]
    "Config flag": [0.4, 0.35]
```

**Remember it as:** *AI output is a draft until something outside the AI verifies it, and verification effort scales with blast radius.*
