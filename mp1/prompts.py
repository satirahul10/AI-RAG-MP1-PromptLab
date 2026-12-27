"""
Graded Mini Project 1 - Prompt Strategies.

Defines four prompting strategies for structured information
extraction from job posting snippets.

This module generates prompts only.
It does not make any LLM API calls.
"""


# ============================================================
# SECTION 0: COMMON EXTRACTION TASK
#
# Purpose:
# Keep the primary extraction objective consistent across
# all four prompting strategies.
#
# Concepts:
#   1. Constants
#   2. Prompt engineering
#   3. Controlled experiments
#   4. JSON output
# ============================================================

EXTRACTION_TASK = (
    "Extract company, role, and years_experience_required "
    "(minimum experience as an integer, or null if unspecified) "
    "from the job posting and return them as a JSON object."
)


# ============================================================
# SECTION 1: ZERO-SHOT PROMPTING
#
# Purpose:
# Establish a baseline by providing a direct instruction
# without examples or a specialist persona.
#
# Concepts:
#   1. Zero-shot prompting
#   2. User message
#   3. Baseline measurement
#
# Course reference:
#   Week 1 and Week 5 Day 1
# ============================================================

def prompt_zero_shot(snippet_text: str) -> list[dict]:
    """Generate a zero-shot prompt."""

    return [
        {
            "role": "user",
            "content": (
                f"{EXTRACTION_TASK}\n\n"
                f"Job posting:\n{snippet_text}"
            ),
        }
    ]


# ============================================================
# SECTION 2: FEW-SHOT PROMPTING
#
# Purpose:
# Provide worked examples to help the model understand
# the required extraction task and expected output format.
#
# Concepts:
#   1. Few-shot prompting
#   2. Input-output examples
#   3. Pattern learning
#   4. Edge-case demonstrations
#
# Course reference:
#   Week 5 Day 1
#
# Important:
# These are independent synthetic examples, not records
# from the official evaluation dataset.
# ============================================================

def prompt_few_shot(snippet_text: str) -> list[dict]:
    """Generate a few-shot prompt with three examples."""

    examples = """
Example 1:
Job posting: Orion Labs is hiring a Backend Engineer with 3 to 5 years of software development experience.

Expected JSON:
{"company": "Orion Labs", "role": "Backend Engineer", "years_experience_required": 3}

Example 2:
Job posting: BluePeak Technologies seeks a Graduate Developer. No previous work experience is required.

Expected JSON:
{"company": "BluePeak Technologies", "role": "Graduate Developer", "years_experience_required": 0}

Example 3:
Job posting: Maple Digital is hiring a Cloud Architect. Candidates should demonstrate cloud expertise. No specific number of years is stated.

Expected JSON:
{"company": "Maple Digital", "role": "Cloud Architect", "years_experience_required": null}
"""

    return [
        {
            "role": "user",
            "content": (
                f"{EXTRACTION_TASK}\n\n"
                f"{examples}\n\n"
                f"Job posting:\n{snippet_text}\n\n"
                "JSON:"
            ),
        }
    ]


# ============================================================
# SECTION 3: STRUCTURED / ROLE-BASED PROMPTING
#
# Purpose:
# Guide the model through a specialist role, explicit task,
# extraction rules and JSON schema.
#
# Concepts:
#   1. System message
#   2. User message
#   3. Role-based prompting
#   4. Structured prompting
#   5. JSON Schema
#
# Course reference:
#   Week 4 Day 1 and Week 5 Day 1
#
# Important:
# The JSON schema is described in the prompt.
# Tool calling and API-enforced schemas are not used,
# as instructed in the MP1 FAQ.
# ============================================================

def prompt_structured(snippet_text: str) -> list[dict]:
    """Generate a structured recruiter prompt."""

    system_prompt = f"""
ROLE: You are an expert recruiter specialising in accurate job posting information extraction.

TASK:
{EXTRACTION_TASK}

RULES:
- Use only information from the job posting.
- Preserve the stated company and job title.
- Extract the minimum stated years of experience.
- Convert numbers written as words into integers.
- Return 0 when no experience is explicitly required.
- Return null when experience is not specified.
- Do not invent missing information.

OUTPUT JSON SCHEMA:
{{
    "type": "object",
    "properties": {{
        "company": {{
            "type": ["string", "null"]
        }},
        "role": {{
            "type": ["string", "null"]
        }},
        "years_experience_required": {{
            "type": ["integer", "null"],
            "minimum": 0
        }}
    }},
    "required": [
        "company",
        "role",
        "years_experience_required"
    ],
    "additionalProperties": false
}}

Return only the extracted JSON object.
"""

    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": f"Job posting:\n{snippet_text}",
        },
    ]


# ============================================================
# SECTION 4: CHAIN-OF-THOUGHT PROMPTING
#
# Purpose:
# Encourage the model to reason carefully about the
# extraction task before returning its final result.
#
# Concepts:
#   1. Reasoning-oriented prompting
#   2. Chain-of-Thought prompting
#   3. Structured final output
#
# Course reference:
#   Official MP1 starter template
# ============================================================

def prompt_cot(snippet_text: str) -> list[dict]:
    """Generate a Chain-of-Thought prompt."""

    return [
        {
            "role": "user",
            "content": (
                "Think step by step before answering.\n\n"
                f"{EXTRACTION_TASK}\n\n"
                f"Job posting:\n{snippet_text}\n\n"
                "Return the final extraction as JSON."
            ),
        }
    ]


# ============================================================
# SECTION 5: PROMPT STRATEGY REGISTRY
#
# Purpose:
# Register all four prompting functions in a dictionary
# for dynamic execution by the asynchronous pipeline.
#
# Concepts:
#   1. Dictionaries
#   2. Function references
#   3. Dynamic function invocation
#   4. Modular programming
#
# Course reference:
#   Official MP1 starter template
# ============================================================

STRATEGIES = {
    "zero_shot": prompt_zero_shot,
    "few_shot": prompt_few_shot,
    "structured": prompt_structured,
    "cot": prompt_cot,
}
