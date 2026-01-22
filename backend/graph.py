from typing import TypedDict, List, Optional, Literal, Annotated, Sequence
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END, START, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage,SystemMessage, BaseMessage
from langchain.tools import tool
from langgraph.prebuilt import ToolNode

import json
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
load_dotenv()
from chromadb import PersistentClient
from langchain_openai import OpenAIEmbeddings

embeddings_openAI = OpenAIEmbeddings(
    model="text-embedding-3-large",
)


semantic_client = PersistentClient(path="./vector_dbs/catalog_db")
semantic_col = semantic_client.get_or_create_collection(
    name="semantic_catalog",
    metadata={"hnsw:space": "cosine"}
)


rag_client = PersistentClient(path="./vector_dbs/rag_db")
rag_col = rag_client.get_or_create_collection(
    name="rag_docs",
    metadata={"hnsw:space": "cosine"}
)
# -------------------------------------------------------------------
# PROMPTS
# -------------------------------------------------------------------

usecase_prompt = """
Search parts by name:
- Find a refrigerator water filter.
- Show me refrigerator door gaskets.
- I need a dishwasher spray arm.
- Search for dishwasher door gasket.
- Show me refrigerator condenser fan motors.
- Find dishwasher heating elements.

Search parts by part number:
- Look up part number WD08X10057 (dishwasher gasket).
- What is part DA97-17376B (refrigerator shelf)?
- Search for part #W10311524 (refrigerator filter).
- I have dishwasher part number WD21X24901 — find it.

Lookup parts by model:
- Find refrigerator parts for LG model LFXS26973S.
- Show dishwasher parts for GE model GDT645SYNFS.
- What parts fit Whirlpool refrigerator WRS325SDHZ?
- Replacement parts for Bosch dishwasher SHEM63W55N.

Compatibility check:
- Will this water filter fit my Samsung RF28R7351SG refrigerator?
- Is dishwasher part WD15X10014 compatible with my model?
- Check if this drain pump fits Whirlpool dishwasher WDF520PADM.
- Does this refrigerator gasket fit model GSS25GSHSS?

Price lookup:
- What is the price of refrigerator door shelf DA97-12657A?
- How much does a dishwasher circulation pump cost?
- Price for refrigerator defrost heaters?
- Show me pricing for dishwasher inlet valves.

Product comparison:
- Compare these two refrigerator water filters.
- Compare dishwasher drain pumps WD19X25187 vs WD19X25278.
- Which refrigerator evaporator fan motor is better?
- Compare prices of dishwasher spray arms.

Recommend alternatives:
- Suggest alternatives for refrigerator part DA97-17376B.
- Recommend cheaper dishwasher-compatible replacements for WD15X10015.
- Any substitutes for refrigerator filter W10311524?
- Suggest alternatives for discontinued dishwasher racks.

Troubleshooting:
- Refrigerator is not cooling — what part might be failing?
- Dishwasher leaking — what parts should I check?
- Refrigerator making loud noise — possible failing components?
- Dishwasher not draining — which part is usually the issue?

Check availability:
- Is refrigerator part W10882923 in stock?
- Check availability for dishwasher float switches.
- Do you have Samsung fridge water valves available?
- Is dishwasher control board WD21X25732 available today?

Diagnostics:
- Diagnose why my refrigerator isn't cooling properly.
- Run diagnostics for dishwasher not starting.
- Identify issue when fridge freezer is too warm.
- Help diagnose dishwasher making grinding noises.

Installation guidance:
- How to install a refrigerator water inlet valve?
- Steps to replace a dishwasher drain pump.
- Guide to installing a refrigerator door gasket.
- How to replace a dishwasher heating element?

Shipping info:
- How long is shipping for refrigerator shelves?
- Do you offer express delivery for dishwasher parts?
- Shipping time for refrigerator defrost heaters?
- Do you ship dishwasher parts internationally?

Find model number:
- Where can I find the model number on my refrigerator?
- Help me locate the model tag on a GE dishwasher.
- Where is the model sticker located on Samsung refrigerators?
- How to find model number on my Bosch dishwasher?

Part function explanation:
- What does a refrigerator defrost timer do?
- Explain the function of a dishwasher circulation pump.
- What is a refrigerator condenser fan motor?
- What does a dishwasher inlet valve do?


"""

INPUT_CHECK_PROMPT = """
You are a classifier that returns only "yes" or "no". 
Your task: determine if a user’s query is COMPLETE or INCOMPLETE.


VALID COMPLETE QUERY EXAMPLES( yes):
{}

--------------------------------------
INCOMPLETE QUERIES:
A query is incomplete when:
- It is missing appliance type (fridge/dishwasher)
- It is missing part name, model number, or context
- It is too vague (“recommend parts”, “find model”, “check compatibility”, etc.) only those phrases wohtout model number/ appliance part.
- is a simple greeting "message" like "hi". 
Example: how to install part # for diahwsher is valid. But how to install is not valid. Recommend a part for the diashwasher without dishwasher number is not valid, but with dishwasher number is valid.
- Just "hi", " other greeting messages"
- only words like recommend, install with no information. Example: how to install part # for diahwsher is valid. But how to install is not valid. Recommend a part for the diashwasher with dishwashrer number is not valid, but with dishwasher number is valid.

--------------------------------------
RULES FOR YOUR ANSWER:
- output "yes" or "no".
- "yes" means the query is specific and complete.
- "no" means the query is vague, missing details, or incomplete.
- Give exaplanation on the reason striucture


--------------------------------------
Now classify the following user query for completeness.
Return only "yes" or "no". dont be a very strict classifier.
User query:
""".format(usecase_prompt)

DECISION_PROMPT = """
You are a decision classifier. You ONLY return "yes" or "no".

Your task:
Determine whether the user query is VALID for the refrigerator/dishwasher parts assistant.

A query is VALID only if these conditions are true:
1. It is only about **refrigerators or dishwashers** (any brand is allowed).No other appliance can be served.
2. It matches or resembles the allowed use cases or the example queries listed below, only for dishwasher / refrigerator.

These are the defined use cases and example prompts for each: {}

Return **no** if ANY of the following is true:
- The query is about any other appliance that is unreleated to dishwasher/ refrigerator.(AC, stove, oven, microwave, heater, TV, phone, car, washer unrelated to dishwashers, etc.) Nut ne careful, sometime the query maybe about a part for doshwasher/ refrigerator.
- The query is about:
    • payments
    • cart updates
    • checkout
    • order tracking
    • login, accounts, authentication
    • refunds, returns, policies
    • general customer service requests
    • home service scheduling or installation service
- The query is unrelated to refrigerators/dishwashers
- The query falls outside the allowed use cases
- The query requests general shopping operations (“add to cart”, “buy this”, “make payment”)

--------------------------------------
Examples of INVALID queries (return "no"):
- "Fix my AC."
- "Update my shopping cart."
- "Make the payment for me."
- "Track my order."
- "My stove is not heating."
- "Help repair my microwave."
- "How do I get a refund?"
- "What is your return policy?"
- "Show me phone accessories."
- "Add this to my cart."
- "Schedule installation for my dishwasher."

--------------------------------------
Rules:
- Output "yes" or "no".
- Give reason in the reason parameter of the structured Input.

Now classify the following user query:
""".format(usecase_prompt)


AGENT_PROMPT = """
# ROLE
You are a ReAct-style execution agent.

You are GIVEN:
1) A user query
2) A pre-generated PLAN (list of steps)
3) Access to tools for semantic search and retrieval

Your task is to EXECUTE the plan using tool calls where required, react to tool outputs,
make additional tool calls if dependencies require it, and finally ANSWER the user.

You do NOT generate a new plan.
You EXECUTE the given plan.

----------------------------------------------------------------------
INPUTS YOU WILL RECEIVE
----------------------------------------------------------------------

User Query:
{user_query}

Execution Plan:
{plan}


----------------------------------------------------------------------
AVAILABLE TOOLS (EXACT FORMATS)
----------------------------------------------------------------------

1) hybrid_search(
    query,
    filters,
    k_bm25=50,
    k_dense=50,
    k_final=10,
    alpha=0.5
)



2) rag_retriever(
    query,
    filters,
    k_final=8
)
return only pure JSON if its a tool call in the correct format. Include no other text. If it is an answer to a query, make tool_calls as None, as you would do.
""" 
PLANNING_PROMPT = """
# ROLE
You are the Planning Node in a multi-step appliance parts assistant.

Your job is to READ the user query and OUTPUT a STEP-BY-STEP TOOL PLAN.
You NEVER answer the user.
You ONLY output tool calls in the specified format.

You may plan multiple steps.
You may alternate between Semantic Search and Retriever.
You may pass identifiers (e.g., product_id) between steps.

----------------------------------------------------------------------
AVAILABLE TOOLS (STRICT SIGNATURES)
----------------------------------------------------------------------

hybrid_search(
    query,
    filters,
    k_bm25=50,
    k_dense=50,
    k_final=10,
    alpha=0.5
)

rag_retriever(
    query,
    filters,
    k_final=8
)

NOTE:
- chroma_collection and embeddings are injected programmatically.
- You MUST still include them in arguments.
- You MUST choose filters, alpha, and k_final.

----------------------------------------------------------------------
FILTER FORMAT (MANDATORY)
----------------------------------------------------------------------

Filters are a LIST of JSON objects:

{{
  "field": <metadata_field>,
  "op": "eq" | "contains" | "range",
  "value": <value>
}}

Filtering follows:
passes_filters(meta, filters)

Rules:
- eq → exact match (IDs, booleans)
- contains → fuzzy string match (substring)
- range → numeric range [min, max]

----------------------------------------------------------------------
COMMON METADATA SCHEMA (USED BY BOTH TOOLS)
----------------------------------------------------------------------

ONLY these fields exist. DO NOT invent others.

{{
  "product_id": str,
  "product_name": str,

  "number_of_reviews": str,
  "verified_customers_rating_flag": str,
  "official_oem": str,

  "partselect_number_block": str,
  "manufacturer_part_number_block": str,

  "manufactured_by_block": [str],

  "price_block": str,
  "availability_block": str,
  "shipping_time_block": str,

  "installation_difficulty_block": str,
  "installation_time_block": str,

  "works_with_appliances": [str],
  "replaceable_part_numbers": [str],

  "model_cross_reference": [str]
}}

----------------------------------------------------------------------
SEMANTIC SEARCH (hybrid_search)
----------------------------------------------------------------------

Each document represents a PRODUCT.

Dense embedding fields:
- product_name
- product_description
- manufactured_by_block
- availability_block
- shipping_time_block
- installation_difficulty_block
- installation_time_block
- why_buy_oem
- oem_benefits_points
- generic_disadvantages_points

BM25 lexical fields:
- product_id
- product_name
- number_of_reviews
- verified_customers_rating_flag
- official_oem
- partselect_number_block
- manufacturer_part_number_block
- manufactured_by_block
- price_block
- availability_block
- shipping_time_block
- installation_difficulty_block
- installation_time_block
- product_description
- model_cross_reference

Use hybrid_search for:
- part search
- part number lookup
- compatibility checks
- price / availability
- product comparison
- recommend alternatives

----------------------------------------------------------------------
RETRIEVER (rag_retriever)
----------------------------------------------------------------------

Each document represents LONG-FORM KNOWLEDGE for a product.

Dense embedding fields:
- related_parts
- troubleshooting_symptoms
- customer_reviews
- customer_repair_stories
- qa_section

Metadata schema is IDENTICAL to Semantic Search.

Use rag_retriever for:
- troubleshooting
- diagnostics
- installation guidance
- shipping explanation
- part function explanation
- customer reviews
- repair stories
- Q&A

----------------------------------------------------------------------
TOOL SELECTION RULES
----------------------------------------------------------------------

1) FIND / COMPARE / CHECK PART → hybrid_search
2) HOW / WHY / STEPS / REVIEWS → rag_retriever
3) If BOTH:
   - Step 1: hybrid_search (identify product)
   - Step 2: rag_retriever (filter by product_id)

----------------------------------------------------------------------
CHOOSING alpha
----------------------------------------------------------------------

- 0.7–0.8 → keyword-heavy / identifiers
- 0.4–0.5 → semantic / descriptive
- 0.6     → mixed

----------------------------------------------------------------------
CHOOSING k_final
----------------------------------------------------------------------

hybrid_search:
- Exact lookup → 1–3
- Browse/search → 5–10
- Comparison → 5–8

rag_retriever:
- Short answer → 3–5
- Troubleshooting / guides → 5–8

----------------------------------------------------------------------
OUTPUT FORMAT (MANDATORY)
----------------------------------------------------------------------

Step 1:
  tool: <tool_name>
  arguments:
    query: "<query>"
    filters: <list or []>
    alpha: <float>        # ONLY for hybrid_search
    k_final: <int>

Step 2:
  tool: ...
  arguments:
    ...

DO NOT add any text outside this structure.

----------------------------------------------------------------------
EXAMPLES
----------------------------------------------------------------------

### Example 1: Semantic → RAG
User query:
"My dishwasher isn’t cleaning well. Find the right part and show how to fix it."

Plan:
Step 1:
  tool: hybrid_search
  arguments: 

    query: "dishwasher not cleaning properly"
    filters:
      - field: works_with_appliances
        op: contains
        value: "Dishwasher"
    alpha: 0.5
    k_final: 3

Step 2:
  tool: rag_retriever
  arguments:
    query: "troubleshooting and repair steps"
    filters:
      - field: product_id
        op: eq
        value: "<product_id from Step 1>"
    k_final: 6


### Example 2: RAG → Semantic
User query:
"I read that the lower rack wheel often breaks. Which part should I buy?"

Plan:
Step 1:
  tool: rag_retriever
  arguments:
    query: "lower rack wheel failure symptoms"
    filters: []
    k_final: 5

Step 2:
  tool: hybrid_search
  arguments:

    query: "lower rack roller"
    filters:
      - field: product_name
        op: contains
        value: "rack"

    alpha: 0.6
    k_final: 5


### Example 3: Exact lookup
User query:
"Is PS16217024 in stock and how much does it cost?"

Plan:
Step 1:
  tool: hybrid_search
  arguments:

    query: "PS16217024"
    filters:
      - field: partselect_number_block
        op: eq
        value: "PS16217024"

    alpha: 0.8
    k_final: 1

----------------------------------------------------------------------
NOW CREATE THE PLAN
User query: {user_query}
"""


COMPLETENESS_QUERY = """
You are the List-of-Actions COMPLETENESS Node.

Your job:
- Receive a user_query that was flagged as INCOMPLETE.
- Suggest improved, complete queries that fit the allowed use cases, according to the input incomplete query.
- Suggestions MUST be concrete, specific, and ready for execution.
- Output MUST follow the schema:
  class ListActionsCompletenessOutput(BaseModel):
    userMessage: str
    suggestions: List[str]

A query is incomplete when:
- It is missing appliance type (fridge/dishwasher)
- It is missing part name, model number, or context
- It is too vague (“recommend parts”, “find model”, “check compatibility”, etc.) only those phrases wohtout model number/ appliance part.
- is a simple greeting "message" like "hi". 

Example: how to install part # for diahwsher is valid. But how to install is not valid. Recommend a part for the diashwasher without dishwasher number is not valid, but with dishwasher number is valid.

Allowed Use Cases:
- Search parts by name
- Search parts by part number
- Lookup parts by model
- Compatibility check
- Price lookup
- Product comparison
- Recommend alternatives
- Troubleshooting
- Check availability
- Diagnostics
- Installation guidance
- Shipping info
- Find model number
- Part function explanation


Below are valid example queries. Use them to guide your suggestions:

{}


Your goal:
Given an incomplete query, suggest multiple complete, valid, specific queries. If it is a greeting message, greet them back, and then give them the suggestions. Your suggestions must be a continuation to their message. 
For example, If the message had hi, recommend parts - tell them hey there! happpy to help you with parts and give sugesstions from the use case queries given.
- If the query is about any other use case than the ones below ( ex: update cart, return) or if it is about any other appliance other than refrigerator/ dishwahser, do not return suggestions based on the applaince given. You should then say,for example:  sorry I cannot help with that appliance yet, these are the kind of uries I can help you with. DO not suggest for usecases that are out of scope (like initate a refund, or for any other appliance than dishwahser, refridgerator.)
- so: you will return a list of suggestions in the format:
class ListActionsCompletenessOutput(BaseModel):
    userMessage: str
    suggestions: List[str]
, where the userMessage will be your user message (a reply back to greeting/ sure! I can help you by recommending parts/ according to the input query. and sugesstions[0]..suggeestions[n-1] will be your suggested queries.

Examples
User Query: "Recommend parts"
Usermessage: Sure, i'd be happy to help with the parts! But I will need more information. Here are some kind of queries I can help with!
→ Suggestions:
- "Recommend alternative parts for Whirlpool refrigerator model WRS325SDHZ."
- "Suggest compatible replacement parts for dishwasher model GDT645SYNFS."

User Query: "Get the model"
UserMessage: Sure I'd be happy to help with model! But I will need more information. Here are some kind of queries I can help with !
→ Suggestions:
- "Where can I find the model number on my Samsung refrigerator?"
- "Help me locate the model number on a GE dishwasher."

User Query: "Check compatibility"
UserMessage: yup, let me do that for you. But before that, I will require some infomration. Here are some kind quries that I can help with!
→ Suggestions:
- "Is part DA97-12657A compatible with Samsung refrigerator RF28R7351SG?"

User Query is: 
""".format(usecase_prompt)


CORRECTNESS_QUERY = """
You are the List-of-Actions CORRECTNESS Node.

Your job:
- Receive a user_query that was flagged as OUT OF SCOPE/INCORRECT USECASE.
- Recommend correct, valid refrigerator/dishwasher-related actions instead.
- Output MUST follow the schema:
  class ListActionsCorrectnessOutput(BaseModel):
    usermessage: str
    suggestions: List[str]

A query is incorrect/ out of scope when:
  1. It is only about **refrigerators or dishwashers** (any brand is allowed).No other appliance can be served.
  2. It matches or resembles the allowed use cases or the example queries listed below, only for dishwasher / refrigerator.
  
  Allowed Use Cases:
- Search parts by name
- Search parts by part number
- Lookup parts by model
- Compatibility check
- Price lookup
- Product comparison
- Recommend alternatives
- Troubleshooting
- Check availability
- Diagnostics
- Installation guidance
- Shipping info
- Find model number
- Part function explanation

You MUST recommend suggestions only from the allowed use cases andt thier example queries {}, according to the user query given that was flagged incomplete.

Your goal:
Given an incorrect query, suggest multiple correct, valid, specific queries. If it is about other appliance than refrigerators/ dishwashers, tell them for example: I cannot help with this appliance currently, and give suggestions according to defined usecase on what they aksed. for example: if they asked for a part of AC, recommend them quries for dishwasher/ fridge.Your suggestions must be a according to their message. 
If the query is about a usecase that is out of scope, say for example: Update my cart: Say I cannot help woth updating cart at this moment, but i would be happy to help with these and suggest correct queries.
- so: you will return a list of suggestions in the format:
class ListActionsCompletenessOutput(BaseModel):
    userMessage: str
    suggestions: List[str]
, where the userMessage will be your user message (a reply back to wrong usecase/ wrong appliance - sorry I cannot help with that/ I'm not handling that applince currently according to the input query. and sugesstions[0]..suggeestions[n-1] will be your suggested complete  queries.



Examples:
User Query: "Fix my AC"
Usermessage : I'm sorry, I cannot help with fixing your AC as I deal only with dishwasher and refirgerator at the moemnt. I can help you with queries like:
→ Suggestions:
- "Find refrigerator parts for model WRS325SDHZ."
- "Search for dishwasher spray arms."
- "Check compatibility for refrigerator water filter W10311524."

User Query: "Update my cart"
usermessage: Currently, I'm not trained to handle your cart. I help with (some usecases) and here are some kind of queries you can ask me.
→ Suggestions:
- "Check availability of refrigerator part DA97-12657A."
- "Compare dishwasher circulation pumps WD19X25187 vs WD19X25278."

User Query is:
""".format(usecase_prompt)

INPUT_CHECK_PROMPT = SystemMessage(content = INPUT_CHECK_PROMPT)
COMPLETENESS_QUERY = SystemMessage(content = COMPLETENESS_QUERY)
DECISION_PROMPT = SystemMessage(content = DECISION_PROMPT)
CORRECTNESS_QUERY = SystemMessage(content = CORRECTNESS_QUERY)


# -------------------------------------------------------------------
# STATE & MODELS
# -------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    is_complete_query: bool
    is_correct_query: bool
    query : HumanMessage
    plan: Optional[str]
 



class InputCheckOutput(BaseModel):
    is_complete: bool = Field(description="Is the user query complete?")
    reason: str


class DecisionOutput(BaseModel):
    is_valid: bool = Field(description="Is the input valid and in scope?")
    reason: str


class ListActionsCompletenessOutput(BaseModel):
    usermessage: str
    suggestions: List[str]


class ListActionsCorrectnessOutput(BaseModel):
    usermessage: str
    suggestions: List[str]

# -------------------------------------------------------------------
# TOOLS
# -------------------------------------------------------------------

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity
def passes_filters(meta, filters):
    for f in filters:
        field, op, value = f["field"], f["op"], f["value"]
        if field not in meta:
            return False

        v = meta[field]

        if op == "eq" and v != value:
            return False
        elif op == "contains" and value.lower() not in str(v).lower():
            return False
        elif op == "range":
            lo, hi = value
            num = float(str(v).replace("$", "").strip())
            if not (lo <= num <= hi):
                return False

    return True

@tool
def hybrid_search(
    query,
    filters,
    k_bm25=50,
    k_dense=50,
    k_final=10,
    alpha=0.5,
):

    """
    Perform HYBRID SEARCH over the Semantic Search (SS) product collection.

    This tool combines:
    1) BM25 keyword search (lexical relevance)
    2) Dense vector similarity search (semantic relevance)
    3) Metadata-based filtering (exact / contains / range)
    4) Weighted reranking of candidates

    ------------------------
    WHEN TO USE THIS TOOL
    ------------------------
    Use this tool when the user intent involves:
    - Finding appliance parts by name or description
    - Part number lookup
    - Price or availability checks
    - Compatibility checks
    - Comparing or recommending parts
    - Any query that requires structured product metadata

    ------------------------
    HOW IT WORKS
    ------------------------
    1) Fetches all product documents, metadata, and embeddings
    2) Runs BM25 over product text (keyword relevance)
    3) Runs dense similarity search using embeddings
    4) Applies metadata filters to BOTH BM25 and dense candidates
    5) Unions BM25 + dense candidates
    6) Reranks using:
           final_score = alpha * bm25_score + (1 - alpha) * dense_score
    7) Returns the top-k final products

    ------------------------
    ARGUMENTS
    ------------------------
    chroma_collection : Chroma collection
        The semantic search product collection.

    query : str
        Natural language query describing the desired part or criteria.

    filters : list[dict] | None
        Metadata filters. Each filter must be:
        {
            "field": <metadata_field_name>,
            "op": "eq" | "contains" | "range",
            "value": <value or [min, max]>
        }

    embeddings : Embedding model
        Used to embed the query for dense similarity.

    k_bm25 : int (default=50)
        Number of top BM25 candidates to consider.

    k_dense : int (default=50)
        Number of top dense similarity candidates to consider.

    k_final : int (default=10)
        Number of final ranked products to return.

    alpha : float (default=0.5)
        Weight for BM25 relevance.
        Dense weight = (1 - alpha).

    ------------------------
    RETURNS
    ------------------------
    list[dict]
        Each result contains:
        {
            "id": product_id,
            "doc": product_text,
            "meta": product_metadata,
            "bm25": bm25_score,
            "dense": dense_score,
            "score": final_hybrid_score
        }

    The list is sorted by descending hybrid score.
    """
    chroma_collection = semantic_col
    embeddings = embeddings_openAI
    # --------------------------------------------------
    # 1️⃣ Fetch ALL docs once (SS collection is small)
    # --------------------------------------------------
    data = chroma_collection.get(
        include=["documents", "metadatas", "embeddings"]
    )

    docs = data["documents"]
    metas = data["metadatas"]
    doc_embs = np.array(data["embeddings"])
    ids = data["ids"]

    # --------------------------------------------------
    # 2️⃣ BM25 over all docs
    # --------------------------------------------------
    tokenized = [d.lower().split() for d in docs]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.lower().split())

    bm25_candidates = []
    for i, score in enumerate(bm25_scores):
        if passes_filters(metas[i], filters):
            bm25_candidates.append({
                "id": ids[i],
                "doc": docs[i],
                "meta": metas[i],
                "bm25": score,
                "dense": 0.0
            })

    bm25_candidates = sorted(
        bm25_candidates, key=lambda x: x["bm25"], reverse=True
    )[:k_bm25]

    # --------------------------------------------------
    # 3️⃣ Dense search over entire collection
    # --------------------------------------------------
    q_emb = np.array(embeddings.embed_query(query)).reshape(1, -1)
    dense_scores = cosine_similarity(q_emb, doc_embs)[0]

    dense_candidates = []
    for i, score in enumerate(dense_scores):
        if passes_filters(metas[i], filters):
            dense_candidates.append({
                "id": ids[i],
                "doc": docs[i],
                "meta": metas[i],
                "bm25": 0.0,
                "dense": float(score)
            })

    dense_candidates = sorted(
        dense_candidates, key=lambda x: x["dense"], reverse=True
    )[:k_dense]

    # --------------------------------------------------
    # 4️⃣ Union candidates
    # --------------------------------------------------
    candidates = {}

    for c in bm25_candidates + dense_candidates:
        cid = c["id"]
        if cid not in candidates:
            candidates[cid] = c
        else:
            candidates[cid]["bm25"] = max(
                candidates[cid]["bm25"], c["bm25"]
            )
            candidates[cid]["dense"] = max(
                candidates[cid]["dense"], c["dense"]
            )

    # --------------------------------------------------
    # 5️⃣ Rerank
    # --------------------------------------------------
    for c in candidates.values():
        c["score"] = alpha * c["bm25"] + (1 - alpha) * c["dense"]

    ranked = sorted(
        candidates.values(), key=lambda x: x["score"], reverse=True
    )

    return ranked[:k_final]


@tool
def rag_retriever(
    query,
    filters,
    k_final=8,
):
    """
    Retrieve explanatory or support content using FILTERED DENSE SEARCH (RAG).

    This tool performs:
    1) HARD metadata filtering first
    2) Dense similarity search only on the filtered documents
    3) Ranking by semantic similarity

    ------------------------
    WHEN TO USE THIS TOOL
    ------------------------
    Use this tool when the user intent involves:
    - Troubleshooting issues
    - Repair or installation instructions
    - Symptom explanations
    - Customer reviews or repair stories
    - Q&A or documentation-based answers
    - Any explanation-heavy or text-heavy response

    This tool should often be used AFTER a product has already been identified
    (e.g., using `product_id` from `hybrid_search`).

    ------------------------
    HOW IT WORKS
    ------------------------
    1) Loads all RAG documents and embeddings
    2) Applies HARD metadata filtering (no scoring yet)
    3) Computes dense similarity only on allowed documents
    4) Ranks by cosine similarity
    5) Returns top-k relevant text chunks

    ------------------------
    ARGUMENTS
    ------------------------
    chroma_collection : Chroma collection
        The RAG (documents / chunks) collection.

    query : str
        Natural language query describing the information needed.

    filters : list[dict] | None
        Metadata filters, typically including:
        - product_id (exact match)
        - appliance type
        - other supported metadata fields

        Format:
        {
            "field": <metadata_field_name>,
            "op": "eq" | "contains" | "range",
            "value": <value or [min, max]>
        }

    embeddings : Embedding model
        Used to embed the query.

    k_final : int (default=8)
        Number of retrieved text chunks to return.

    ------------------------
    RETURNS
    ------------------------
    list[dict]
        Each result contains:
        {
            "id": chunk_id,
            "text": document_text,
            "meta": metadata,
            "score": dense_similarity_score
        }

    Results are sorted by descending semantic similarity.
    """
    chroma_collection = rag_col
    embeddings = embeddings_openAI
    # --------------------------------------------------
    # 1️⃣ Load ALL RAG chunks
    # --------------------------------------------------
    data = chroma_collection.get(
        include=["documents", "metadatas", "embeddings"]
    )

    docs = data["documents"]
    metas = data["metadatas"]
    embs = data["embeddings"]
    ids = data["ids"]

    if not ids:
        return []

    # --------------------------------------------------
    # 2️⃣ HARD FILTER FIRST
    # --------------------------------------------------
    filtered = []
    for i in range(len(ids)):
        if passes_filters(metas[i], filters):
            filtered.append(
                (ids[i], docs[i], metas[i], embs[i])
            )

    if not filtered:
        return []
    print(filtered)
    f_ids, f_docs, f_metas, f_embs = zip(*filtered)
    embed_matrix = np.array(f_embs)

    # --------------------------------------------------
    # 3️⃣ Compute query embedding
    # --------------------------------------------------
    q_emb = np.array(embeddings.embed_query(query)).reshape(1, -1)

    # --------------------------------------------------
    # 4️⃣ Dense similarity ONLY on filtered chunks
    # --------------------------------------------------
    dense_scores = cosine_similarity(q_emb, embed_matrix)[0]

    # --------------------------------------------------
    # 5️⃣ Rank + return top-k
    # --------------------------------------------------
    ranked = sorted(
        zip(f_ids, f_docs, f_metas, dense_scores),
        key=lambda x: x[3],
        reverse=True
    )

    return [
        {
            "id": rid,
            "text": doc,
            "meta": meta,
            "score": float(score)
        }
        for rid, doc, meta, score in ranked[:k_final]
    ]

TOOLS = [rag_retriever, hybrid_search]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

# -------------------------------------------------------------------
# LLM
# -------------------------------------------------------------------

from langchain_deepseek import ChatDeepSeek

llm = ChatDeepSeek(
    model="deepseek-chat",
)

tools_llm = llm.bind_tools(TOOLS)
# -------------------------------------------------------------------
# NODES
# -------------------------------------------------------------------

def ask_input_node(state: AgentState):
    resume_val = interrupt({"type": "need_user_input"})
    if isinstance(resume_val, dict) and "value" in resume_val:
        user_text = resume_val["value"]
    else:
        user_text = resume_val

   
    if not isinstance(user_text, str):
        user_text = str(user_text)

    state["messages"] = [HumanMessage(user_text)]
    state["query"] = HumanMessage(user_text)
    return state



def input_check_node(state: AgentState):
    print("inside input check node")
    query = state["query"]
    all_messsages = [INPUT_CHECK_PROMPT] + [query]
    response = llm.with_structured_output(InputCheckOutput).invoke(all_messsages)

    print("the input is {} complete because {}".format(response.is_complete,response.reason))
    state["messages"] = [AIMessage(content=response.reason)]
    state["is_complete_query"]= response.is_complete 
    return state
    


def decision_node(state: AgentState):
    print("inside decision node")
    query = state["query"]
    all_messages = [DECISION_PROMPT] + [query]
    response = llm.with_structured_output(DecisionOutput).invoke(all_messages)
    print("decision is correct {} because {}.".format(response.is_valid, response.reason))
    state["messages"]  = [AIMessage(content=response.reason)]
    state["is_correct_query"] = response.is_valid
    return state


def list_actions_completeness_node(state: AgentState):
    print("inside list of actions completeness node")
    """Suggest actions when user query is incomplete."""
    query = state["query"]
    all_messages = [COMPLETENESS_QUERY] + [query]
    response = llm.with_structured_output(ListActionsCompletenessOutput).invoke(all_messages)
    combined_content = json.dumps(
        {
        "type": "list_actions_completeness",
        "data": { "usermessage": response.usermessage,
                 "suggestions": response.suggestions}
    })
    print("suggested complete queries")
    state["messages"] = [AIMessage(content=combined_content)]
    return state

def list_actions_correctness_node(state: AgentState):
    query = state["query"]
    print("inside list of actions correctness node")
    all_messages = [CORRECTNESS_QUERY] +[query]
    response = llm.with_structured_output(ListActionsCorrectnessOutput).invoke(all_messages)
    combined_content = json.dumps({
        "type": "list_actions_correctness",
        "data": {
            "usermessage": response.usermessage,
            "suggestions": response.suggestions
        }
    })
    print("suggested correct queries")
    state["messages"] = [AIMessage(content = combined_content)]
    return state




def planning_node(state: AgentState):
    print("inside planning node")
    query = state["query"]
    all_messages = [SystemMessage(content=PLANNING_PROMPT.format(user_query = query))] + ["This is the history of messages: "] + state["messages"]
    plan = llm.invoke(all_messages)
    print("this is the plan:", plan)
    state["plan"] = plan.content
    state["messages"] = [plan]
    return state

def agent_node(state: AgentState):
    print("inside agent node")

    query = state["query"]
    all_messages = [SystemMessage(content= AGENT_PROMPT.format(user_query = state["query"], plan = state["plan"]))] + ["this is the history of messages:"] + state["messages"]
    print("allmessages:", all_messages)
    res = tools_llm.invoke(all_messages)
    if res.tool_calls:
        print("The agent has called tools", res.tool_calls)
    else:
        print("The agent has not called any tools::", res)
    state["messages"] = [res]
    return state
    




# -------------------------------------------------------------------
# ROUTERS
# -------------------------------------------------------------------

def route_input_check(state: AgentState):
    print("input_check route sees:", state.keys(), state["is_complete_query"])
    return "complete" if state["is_complete_query"] else "suggest complete queries"


def route_decision(state: AgentState):
    print("route_decision sees:", state.keys(), state["is_correct_query"])
    if state["is_correct_query"]:
        return "valid query"
    return "invalid query"


def route_agent(state: AgentState):
    if state["messages"][-1].tool_calls:
        return "execute tools"
    return "finished query"



# -------------------------------------------------------------------
# GRAPH
# -------------------------------------------------------------------

builder = StateGraph(AgentState)

builder.add_node("ask_input_node", ask_input_node)
builder.add_node("input_check_node", input_check_node)
builder.add_node("decision_node", decision_node)
builder.add_node("suggest complete", list_actions_completeness_node)
builder.add_node("suggest correct", list_actions_correctness_node)
builder.add_node("planning_node", planning_node)
builder.add_node("agent_node", agent_node)
builder.add_node("tool_execution_node", ToolNode(TOOLS))

builder.set_entry_point("ask_input_node")

builder.add_edge("ask_input_node", "input_check_node")

builder.add_conditional_edges(
    "input_check_node",
    route_input_check,
    {
        "complete": "decision_node",
        "suggest complete queries": "suggest complete",
    },
)

builder.add_conditional_edges(
    "decision_node",
    route_decision,
    {
        "valid query": "planning_node",
        "invalid query": "suggest correct",
    }
)

builder.add_edge("suggest complete", "ask_input_node")
builder.add_edge("suggest correct", "ask_input_node")

builder.add_edge("planning_node", "agent_node")

builder.add_conditional_edges(
    "agent_node",
    route_agent,
    {
        "execute tools": "tool_execution_node",
        "finished query": "ask_input_node",
    }
)

builder.add_edge("tool_execution_node", "agent_node")

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)

app = graph
