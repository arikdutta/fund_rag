"""
Sample fund research corpus (synthetic — for demo purposes only, not investment
advice). Each document carries metadata used for filtering in the vector store.
"""

FUND_DOCUMENTS = [
    {
        "fund": "FCNTX",
        "doc_type": "fact_sheet",
        "as_of": "2025-03-31",
        "text": (
            "Fidelity Contrafund (FCNTX) is a large-cap growth fund that seeks capital "
            "appreciation by investing in companies whose value the manager believes is "
            "not fully recognized by the market.\n"
            "The fund carries a net expense ratio of 0.39% and holds a concentrated "
            "portfolio with heavy weighting toward mega-cap technology and communication "
            "services names.\n"
            "Top holdings historically include leading semiconductor, cloud, and "
            "consumer internet companies. The fund is benchmarked against the S&P 500."
        ),
    },
    {
        "fund": "FBGRX",
        "doc_type": "fact_sheet",
        "as_of": "2025-03-31",
        "text": (
            "Fidelity Blue Chip Growth Fund (FBGRX) invests primarily in well-known, "
            "established large- and mid-cap growth companies.\n"
            "It has a net expense ratio of 0.48% and pursues above-average earnings "
            "growth, with significant exposure to information technology, artificial "
            "intelligence infrastructure, and consumer discretionary sectors."
        ),
    },
    {
        "fund": "FBGRX",
        "doc_type": "risk_note",
        "as_of": "2025-02-28",
        "text": (
            "Key risks for the Blue Chip Growth Fund include high concentration in "
            "technology names, which increases sensitivity to interest-rate moves and "
            "valuation compression.\n"
            "Growth-style investing can underperform value during rotations. The fund's "
            "AI-related holdings add thematic concentration risk if capital-expenditure "
            "cycles slow. Currency and single-stock volatility are additional factors."
        ),
    },
    {
        "fund": "FLPSX",
        "doc_type": "fact_sheet",
        "as_of": "2025-03-31",
        "text": (
            "Fidelity Low-Priced Stock Fund (FLPSX) targets companies trading at low "
            "prices, often mid- and small-cap value names, with a global mandate.\n"
            "It has a net expense ratio of 0.52% and emphasizes downside protection and "
            "diversification across hundreds of holdings, giving it a lower technology "
            "weighting than the growth-oriented funds."
        ),
    },
    {
        "fund": "FXAIX",
        "doc_type": "fact_sheet",
        "as_of": "2025-03-31",
        "text": (
            "Fidelity 500 Index Fund (FXAIX) is a passive fund tracking the S&P 500 "
            "index.\n"
            "With an ultra-low net expense ratio of 0.015%, it offers broad U.S. "
            "large-cap exposure and is commonly used as a low-cost core holding. Sector "
            "weights mirror the index, including substantial technology exposure."
        ),
    },
    {
        "fund": "FCNTX",
        "doc_type": "commentary",
        "as_of": "2025-01-15",
        "text": (
            "Manager commentary: the Contrafund team continues to favor companies with "
            "durable competitive advantages and strong free-cash-flow generation.\n"
            "The team trimmed exposure to richly valued software and added selectively to "
            "AI-enablement and semiconductor supply-chain leaders, viewing them as "
            "beneficiaries of secular compute demand."
        ),
    },
]
