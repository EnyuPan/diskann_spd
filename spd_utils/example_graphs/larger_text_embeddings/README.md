# Google News Word2Vec vectors

`word2vec_to_fvecs.py` loads Google's pre-trained binary Word2Vec model, looks up the
words in `wiki-100k.txt`, and writes the matching vectors as fvecs records. Each
record contains a little-endian 32-bit dimension followed by that many little-endian
32-bit floats, as in `text_embeddings/embedding_analysis.py`.

Install Gensim and NumPy, download `GoogleNews-vectors-negative300.bin.gz` into the `build/data` folder, and
decompress it by running the following:
```
gzip -dk GoogleNews-vectors-negative300.bin.gz # decompress the downloaded .gz
# generate the fvecs file from the .bin file
python3 ../spd_utils/example_graphs/larger_text_embeddings/word2vec_to_fvecs.py \
  --model data/GoogleNews-vectors-negative300.bin
```
The model is large and requires several gigabytes of memory.


By default, the `word2vec_to_fvecs.py` script writes `wiki-100k-google-news.fvecs` and
`wiki-100k-google-news.words.txt` in the same folder as this README. Each line in the words
file identifies the corresponding fvecs row. Dataset words missing from the
Google News vocabulary are skipped and counted; the remaining rows retain the
dataset's original order and the model's original (unnormalized) vectors.

Use `--dataset`, `--output`, and `--vocab-output` to select different input and
output paths. The binary model is loaded with Gensim's
`KeyedVectors.load_word2vec_format(..., binary=True)`.


To generate the coordinates.csv file, convert the fvecs dataset to csv: 
```
python fvecs_to_csv.py [fvecs file] [path for output csv file] --round_to [number of decimal places]
```



After that,
since `build_memory_index` expects `.fbin`, convert the generated `.fvecs` to an `.fbin` file for usage by `build_memory_index`. 
Then, build the `graph.txt` file from the repository’s build/ directory, following the pattern in `spd_utils/README.md`:
```
# convert fvecs to an .fbin file (which will be stored in build/data)
./apps/utils/fvecs_to_bin float \
  ../spd_utils/example_graphs/larger_text_embeddings/wiki-100k-google-news.fvecs \
  data/wiki-100k-google-news.fbin

# build graph.txt (+graph.txt.start) adj list file
./apps/build_memory_index --data_type float --dist_fn l2 \
  --data_path data/wiki-100k-google-news.fbin \
  --index_path_prefix data/wiki-100k-google-news_R32_L50_A1.2 \
  -R 32 -L 50 --alpha 1.2 \
  --graph_output ../spd_utils/example_graphs/larger_text_embeddings/graph.txt
```