## don't hate, evaluate

echo hf_checkpoints/1st/1000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/1000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/2000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/2000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/3000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/3000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/4000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/4000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/5000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/5000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/6000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/6000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/7000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/7000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/8000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/8000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/9000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/9000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/10000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/10000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/1000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/1000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/2000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/2000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/3000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/3000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/4000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/4000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/5000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/5000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/6000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/6000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/7000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/7000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/8000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/8000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/9000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/9000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/10000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/10000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/1000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/1000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/2000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/2000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/3000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/3000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/4000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/4000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/5000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/5000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/6000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/6000 | grep -A 2 '### AVERAGE ACCURACY'