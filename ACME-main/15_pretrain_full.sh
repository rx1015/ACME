for sl in  '6.5e-5' #You can change the sl to find the best hyperparameter.
do
		echo ${sl}
		python3.8 autodl-tmp/AoM-main/MAESC_training.py \
          --device cuda:0 \
          --dataset twitter15 /root/autodl-tmp/AoM-main/src/data/jsons/twitter15_info.json \
          --checkpoint_dir /root/autodl-tmp/mytrain/train15 \
          --model_config /root/autodl-tmp/AoM-main/config/pretrain_base.json \
          --log_dir /root/mytrain/log/train15 \
          --num_beams 4 \
          --eval_every 1 \
          --lr ${sl} \
          --batch_size 16  \
          --epochs 35 \
          --grad_clip 5 \
          --warmup 0.1 \
          --seed 32 \
          --checkpoint autodl-tmp/checkpoint/pytorch_model.bin \
          --rank 0 \
          --trc_pretrain_file autodl-tmp/TRC_ckpt/pytorch_model.bin \
          --nn_attention_on \
          --nn_attention_mode 0\
          --trc_on \
          --gcn_on \
          --dep_mode 2 \
          --sentinet \
#          --no_train


done
