_PAPER_DOI = "10.21105/joss.06060"
SOFTWARE_CITATION_URL = f"https://doi.org/{_PAPER_DOI}"


def cite() -> str:
    """Return the preferred software citation for xeofs as a BibTeX string."""
    return f"""@article{{xeofs_development_team,
  author  = {{Rieger, Niclas and Levang, Samuel J.}},
  title   = {{xeofs: Comprehensive {{EOF}} analysis in {{Python}} with {{xarray}}}},
  journal = {{Journal of Open Source Software}},
  year    = {{2024}},
  volume  = {{9}},
  number  = {{93}},
  pages   = {{6060}},
  doi     = {{{_PAPER_DOI}}},
  url     = {{{SOFTWARE_CITATION_URL}}}
}}"""
