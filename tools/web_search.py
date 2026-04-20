import json
from datetime import datetime


# ── Mock search database ─────────────────────────────────
# In production this would call a real search API.
# The mock returns realistic data so you can test agent logic.

MOCK_SEARCH_DB = {
    "python": {
        "results": [
            {
                "title": "Python.org — Official Python Website",
                "url": "https://python.org",
                "snippet": "Python is a programming language that lets you work quickly and integrate systems more effectively.",
                "relevance": 0.99
            },
            {
                "title": "Python Tutorial — W3Schools",
                "url": "https://w3schools.com/python",
                "snippet": "Python is a popular general-purpose programming language. It is used in web development, data science, AI, and more.",
                "relevance": 0.87
            }
        ]
    },
    "anthropic": {
        "results": [
            {
                "title": "Anthropic — AI Safety Company",
                "url": "https://anthropic.com",
                "snippet": "Anthropic is an AI safety company working to build reliable, interpretable, and steerable AI systems.",
                "relevance": 0.99
            },
            {
                "title": "Claude by Anthropic",
                "url": "https://claude.ai",
                "snippet": "Claude is a next-generation AI assistant built by Anthropic, designed to be helpful, harmless, and honest.",
                "relevance": 0.94
            }
        ]
    },
    "fastapi": {
        "results": [
            {
                "title": "FastAPI — Modern Web Framework",
                "url": "https://fastapi.tiangolo.com",
                "snippet": "FastAPI is a modern, fast web framework for building APIs with Python based on standard Python type hints.",
                "relevance": 0.99
            }
        ]
    },
    "n8n": {
        "results": [
            {
                "title": "n8n — Workflow Automation",
                "url": "https://n8n.io",
                "snippet": "n8n is an extendable workflow automation tool that enables you to connect anything to everything.",
                "relevance": 0.99
            }
        ]
    },
    "stable diffusion": {
        "results": [
            {
                "title": "Stable Diffusion — Open Source AI Image Generation",
                "url": "https://stability.ai",
                "snippet": "Stable Diffusion is a deep learning text-to-image model released in 2022, capable of generating photorealistic images from text prompts.",
                "relevance": 0.98
            }
        ]
    }
}

# Default results for queries not in the database
DEFAULT_RESULTS = [
    {
        "title": "Search result for: {query}",
        "url": "https://example.com/search?q={query}",
        "snippet": "This is a mock search result for '{query}'. In production this would return real search results.",
        "relevance": 0.5
    }
]


def web_search(query: str, num_results: int = 3) -> dict:
    """
    Perform a web search and return results.
    Currently uses a mock database — replace with real API in production.
    """
    print(f"\n  [Tool executing] web_search(query='{query}', num_results={num_results})")

    query_lower = query.lower().strip()

    # Find matching results from mock database
    results = []
    for keyword, data in MOCK_SEARCH_DB.items():
        if keyword in query_lower:
            results.extend(data["results"])

    # Sort by relevance
    results = sorted(results, key=lambda x: x["relevance"], reverse=True)

    # If no results found, return default
    if not results:
        results = [
            {
                "title": r["title"].format(query=query),
                "url": r["url"].format(query=query),
                "snippet": r["snippet"].format(query=query),
                "relevance": r["relevance"]
            }
            for r in DEFAULT_RESULTS
        ]

    # Limit to requested number
    results = results[:num_results]

    output = {
        "query": query,
        "num_results": len(results),
        "timestamp": datetime.now().isoformat(),
        "results": results,
        "is_mock": True  # flag so model knows this is simulated data
    }

    print(f"  [Tool result] {len(results)} results for '{query}'")
    return output


# ── Tool definition ──────────────────────────────────────

WEB_SEARCH_TOOL = {
    "name": "web_search",
    "description": (
        "Search the web for information about any topic. "
        "Use this when the user asks about facts, current events, "
        "people, companies, technologies, definitions, or anything "
        "that requires looking up information. "
        "Do NOT use this for mathematical calculations — use calculate instead. "
        "Do NOT use this for weather — use get_weather or get_forecast instead. "
        "Use this as a general knowledge and research tool."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "The search query. Be specific and concise. "
                    "Examples: 'What is FastAPI', 'Anthropic company overview', "
                    "'Python programming language features'"
                )
            },
            "num_results": {
                "type": "integer",
                "description": "Number of results to return. Between 1 and 5. Default is 3.",
                "minimum": 1,
                "maximum": 5
            }
        },
        "required": ["query"]
    }
}

if __name__ == "__main__":
    tests = [
        ("Python programming language", 2),
        ("Anthropic Claude AI", 3),
        ("something obscure not in database", 3),
    ]

    for query, num in tests:
        result = web_search(query, num)
        print(f"\nQuery: {query}")
        print(f"Results: {json.dumps(result, indent=2)}\n")