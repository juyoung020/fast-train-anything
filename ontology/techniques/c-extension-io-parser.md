# C extension for large CSV and triangulation (.tri) reads: count rows first, allocate NumPy arrays once, fill per column (`c-extension-io-parser`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`, `python-overhead`
- Repositories: 1

Also known as: Read big CSV and triangulation (.tri) files with a C extension - count rows first, allocate the NumPy array once and fill column by column

## Cases

### [nasa/cape](../../analyses/nasa__cape.md)

- Evidence: [src/capec_CSVFile.c · capec_CSVFileCountLines / capeCSV_ReadFLOAT32](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/src/capec_CSVFile.c), [src/_capemodule.c · _cape extension module](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/src/_capemodule.c), [src/capec_Tri.c · triangulation reading](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/src/capec_Tri.c)
- Use in training: For repeated large-text post-processing such as parsing training logs and datasets, use a native parser with a row-count pre-pass + pre-allocation
- Pitfalls: Falls back to the Python path if the C extension is absent (inferred - typical configuration)

```
// Count data lines in open file
size_t capec_CSVFileCountLines(FILE *fp)
int capeCSV_ReadFLOAT32(FILE *fp, float *coldata, size_t irow)
```

