#!/bin/bash

# File containing list of URLs to download
URL_LIST="huggingface_urls.txt"

# Prepare the list of URLs for downloading
echo "https://huggingface.co/CohereForAI/c4ai-command-r-plus/resolve/main/config.json?download=true" > $URL_LIST
echo "https://huggingface.co/CohereForAI/c4ai-command-r-plus/resolve/main/tokenizer_config.json?download=true" >> $URL_LIST
echo "https://huggingface.co/CohereForAI/c4ai-command-r-plus/resolve/main/special_tokens_map.json?download=true" >> $URL_LIST
echo "https://huggingface.co/CohereForAI/c4ai-command-r-plus/resolve/main/tokenizer.json?download=true" >> $URL_LIST

for i in $(seq -f "%05g" 1 44)
do
    echo "https://huggingface.co/CohereForAI/c4ai-command-r-plus/resolve/main/model-${i}-of-00044.safetensors?download=true" >> $URL_LIST
done

# Directory where files will be downloaded
TARGET_DIR="/mimer/NOBACKUP/groups/oskho10-nlp/mathias-ai-academy/ADDS-download"

# Use ADDS to initiate the download
addsctl create -i $URL_LIST -d $TARGET_DIR
