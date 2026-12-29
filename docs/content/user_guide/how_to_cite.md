(cite-xeofs)=
# How should I cite xeofs?

## Cite the xeofs paper

If you use xeofs in scientific work, cite the software paper:

Rieger, N. & Levang, S. J. (2024). xeofs: Comprehensive EOF analysis in Python with xarray.
*Journal of Open Source Software*, 9(93), 6060. <https://doi.org/10.21105/joss.06060>

For example, in a methods section:

> We performed the analysis using xeofs (Rieger & Levang, 2024).

Use the following BibTeX entry or retrieve it offline from your installation with {py:func}`xeofs.cite`:

```python
import xeofs

print(xeofs.cite())
```

```bibtex
@article{xeofs_development_team,
  author  = {Rieger, Niclas and Levang, Samuel J.},
  title   = {xeofs: Comprehensive {EOF} analysis in {Python} with {xarray}},
  journal = {Journal of Open Source Software},
  year    = {2024},
  volume  = {9},
  number  = {93},
  pages   = {6060},
  doi     = {10.21105/joss.06060},
  url     = {https://doi.org/10.21105/joss.06060}
}
```

Additionally, xeofs analysis results includes a
`software_citation` attribute linking to this paper.

## Cite the original methods separately

Credit the original publications for the methods you used in addition to citing
the xeofs paper. Check the model’s [API documentation](../api_reference/index.rst)
for a **References** section. If none is provided, consult the original
literature for the method.

## Identify the exact software release

For reproducibility, record the installed version:

```python
from importlib.metadata import version

print(version("xeofs"))
```

To include a release DOI, open the [xeofs archive on Zenodo](https://doi.org/10.5281/zenodo.6323011).
Under **Versions**, open the record that matches your installed version and use
that record’s citation and DOI. For instance, [10.5281/zenodo.10897729](https://doi.org/10.5281/zenodo.10897729)
identifies release `v2.3.2`. The archive DOI `10.5281/zenodo.6323011` represents all
versions.
