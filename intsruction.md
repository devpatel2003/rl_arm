python training_script.py --config config_yaw.yaml

python test_model.py sac_yaw_results/best_model/best_model --config config_yaw.yaml

python test_model.py sac_results/best_model/best_model


python her_training_script.py --config config_yaw.yaml

Step 1 — transfer weights:


python transfer_weights.py \
    --sac sac_yaw_results/SAC_2/grip10percent.zip \
    --out sac_yaw_results/her_warmstart \
    --config config_yaw.yaml

Step 2 — train HER from the warmstart:


python her_training_script.py --config config_yaw.yaml

python her_curriculum_script.py --config config_yaw.yaml
