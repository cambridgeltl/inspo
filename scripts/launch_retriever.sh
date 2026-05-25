#!/bin/bash

set -euo pipefail

FILE_PATH=./data
INDEX_FILE=$FILE_PATH/e5_Flat.index
CORPUS_FILE=$FILE_PATH/wiki-18.jsonl
RETRIEVER_NAME=e5
RETRIEVER_PATH=intfloat/e5-base-v2

python search_r1/search/retrieval_server.py \
    --index_path $INDEX_FILE \
    --corpus_path $CORPUS_FILE \
    --topk 3 \
    --retriever_name $RETRIEVER_NAME \
    --retriever_model $RETRIEVER_PATH \
    --faiss_gpu
