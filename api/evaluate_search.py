import requests
import json
from typing import List, Dict, Tuple


# test queries with expected relevant verses
TEST_QUERIES = [
    {
        "query": "love thy neighbor",
        "expected_books": ["Matthew", "Mark", "Luke", "Leviticus"],  # the actual commandment
        "description": "should find the golden rule passages"
    },
    {
        "query": "faith without works is dead",
        "expected_books": ["James"],  # james 2:26
        "description": "specific theological concept"
    },
    {
        "query": "the lord is my shepherd",
        "expected_books": ["Psalm"],  # psalm 23
        "description": "famous psalm opening"
    },
    {
        "query": "in the beginning god created",
        "expected_books": ["Genesis"],  # genesis 1:1
        "description": "creation account"
    },
    {
        "query": "fear not for i am with you",
        "expected_books": ["Isaiah"],  # isaiah 41:10, 43:5
        "description": "comfort and reassurance"
    },
    {
        "query": "resurrection and eternal life",
        "expected_books": ["John", "1 Corinthians", "Romans"],
        "description": "resurrection theology"
    },
    {
        "query": "blessed are the peacemakers",
        "expected_books": ["Matthew"],  # matthew 5:9 beatitudes
        "description": "beatitudes passage"
    },
    {
        "query": "forgiveness and mercy",
        "expected_books": ["Matthew", "Luke", "Ephesians", "Colossians"],
        "description": "forgiveness teachings"
    },
    {
        "query": "wisdom and understanding",
        "expected_books": ["Proverbs", "James", "1 Kings"],  # solomon's wisdom
        "description": "wisdom literature"
    },
    {
        "query": "faith hope and love",
        "expected_books": ["1 Corinthians"],  # 1 cor 13:13
        "description": "theological virtues"
    }
]


def search_verses(query: str, top_k: int = 10) -> Dict:
    """query the semantic search api"""
    url = "http://localhost:5001/search"
    payload = {"query": query, "top_k": top_k}

    response = requests.post(url, json=payload)
    response.raise_for_status()

    return response.json()


def evaluate_query(test_case: Dict, top_k: int = 10) -> Dict:
    """evaluate a single query"""
    query = test_case["query"]
    expected_books = test_case["expected_books"]

    results = search_verses(query, top_k)

    # extract books from results
    found_books = [r["book"] for r in results["results"]]

    # calculate hits (how many expected books appear in top_k)
    hits = sum(1 for book in expected_books if book in found_books)
    precision = hits / len(expected_books) if expected_books else 0

    # check if any expected book is in top 3
    top3_books = found_books[:3]
    top3_hit = any(book in top3_books for book in expected_books)

    # average similarity score
    avg_similarity = sum(r["similarity"] for r in results["results"]) / len(results["results"])

    return {
        "query": query,
        "description": test_case["description"],
        "expected_books": expected_books,
        "found_books": found_books[:5],  # top 5 for display
        "hits": hits,
        "total_expected": len(expected_books),
        "precision": precision,
        "top3_hit": top3_hit,
        "avg_similarity": avg_similarity,
        "top_result": results["results"][0] if results["results"] else None
    }


def run_evaluation(top_k: int = 10):
    """run full evaluation on all test queries"""
    print("="*80)
    print("semantic search evaluation")
    print("="*80)
    print(f"\nevaluating {len(TEST_QUERIES)} test queries with top_k={top_k}\n")

    results = []
    total_precision = 0
    top3_hits = 0

    for i, test_case in enumerate(TEST_QUERIES, 1):
        print(f"[{i}/{len(TEST_QUERIES)}] query: \"{test_case['query']}\"")

        try:
            eval_result = evaluate_query(test_case, top_k)
            results.append(eval_result)

            total_precision += eval_result["precision"]
            if eval_result["top3_hit"]:
                top3_hits += 1

            # print results
            print(f"  expected: {', '.join(eval_result['expected_books'])}")
            print(f"  top result: {eval_result['top_result']['reference']} ({eval_result['top_result']['similarity']:.3f})")
            print(f"  found in top 5: {', '.join(eval_result['found_books'])}")
            print(f"  precision: {eval_result['precision']:.2%} ({eval_result['hits']}/{eval_result['total_expected']})")
            print(f"  top-3 hit: {'✓' if eval_result['top3_hit'] else '✗'}")
            print()

        except Exception as e:
            print(f"  error: {e}\n")

    # summary statistics
    print("="*80)
    print("summary")
    print("="*80)
    print(f"total queries: {len(results)}")
    print(f"average precision: {total_precision/len(results):.2%}")
    print(f"top-3 hit rate: {top3_hits/len(results):.2%} ({top3_hits}/{len(results)})")

    avg_sim = sum(r["avg_similarity"] for r in results) / len(results)
    print(f"average similarity score: {avg_sim:.4f}")
    print()

    # save results to file
    output_file = "evaluation_results.json"
    with open(output_file, 'w') as f:
        json.dump({
            "test_queries": len(results),
            "top_k": top_k,
            "average_precision": total_precision / len(results),
            "top3_hit_rate": top3_hits / len(results),
            "average_similarity": avg_sim,
            "detailed_results": results
        }, f, indent=2)

    print(f"detailed results saved to: {output_file}")
    print("="*80)


def manual_test_queries():
    """run manual test queries to inspect results"""
    print("="*80)
    print("manual query inspection")
    print("="*80)

    test_queries = [
        "god is love",
        "faith and righteousness",
        "jesus christ savior",
        "holy spirit power",
        "prayer and worship"
    ]

    for query in test_queries:
        print(f"\nquery: \"{query}\"")
        print("-" * 80)

        results = search_verses(query, top_k=5)

        for i, verse in enumerate(results["results"], 1):
            print(f"{i}. {verse['reference']} (similarity: {verse['similarity']:.3f})")
            print(f"   {verse['text'][:100]}...")
        print()


if __name__ == "__main__":
    print("\n" + "="*80)
    print("bible verse semantic search evaluation")
    print("word2vec embeddings (100-dim, trained on kjv)")
    print("="*80 + "\n")

    # run structured evaluation
    run_evaluation(top_k=10)

    # run manual inspection
    print("\n")
    manual_test_queries()
