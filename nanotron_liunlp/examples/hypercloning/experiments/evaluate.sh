## don't hate, evaluate

echo hf_checkpoints/1st/500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/1000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/1000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/1500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/1500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/2000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/2000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/2500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/2500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/3000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/3000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/1st/3333
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/1st/3333 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/1000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/1000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/1500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/1500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/2000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/2000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/2500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/2500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/3000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/3000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/2nd/3333
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/2nd/3333 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/1000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/1000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/1500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/1500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/2000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/2000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/2500
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/2500 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/3000
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/3000 | grep -A 2 '### AVERAGE ACCURACY'
echo hf_checkpoints/3rd/3333
python -m evaluation_pipeline.sentence_zero_shot.run --data_path evaluation_data/fast_eval/blimp_fast --task blimp  --backend causal --output_dir results_fast_eval --save_predictions --model_path_or_name ../hf_checkpoints/3rd/3333 | grep -A 2 '### AVERAGE ACCURACY'


