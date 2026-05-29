from typing import Optional, Tuple
from fastNLP.modules import Seq2SeqEncoder, Seq2SeqDecoder, State
from transformers import BartTokenizer
from PIL import Image
import numpy as np
import torch
# print(torch.__version__)    2.4.1+cu121
import torch.nn.functional as F
from src.model.modeling_bart import (PretrainedBartModel, BartEncoder,
                                     BartDecoder, BartModel,
                                     BartClassificationHead,
                                     _make_linear_from_emb,
                                     _prepare_bart_decoder_inputs)

from src.model.config import MultiModalBartConfig
from src.model.modules import MultiModalBartEncoder, MultiModalBartDecoder_span, Span_loss
import torch.nn as nn

# from src.model.myGCN import GCN
from src.model.GCN import GCN
from src.model.modules import SEAttention

import random
import math
from src.model.GAT import GAT
class MultiModalBartModel_AESC(PretrainedBartModel):
    def build_model(self,
                    args,
                    bart_model,
                    tokenizer,
                    label_ids,
                    config,
                    decoder_type=None,
                    copy_gate=False,
                    use_encoder_mlp=False,
                    use_recur_pos=False,
                    tag_first=False):
        if args.bart_init:
            model = BartModel.from_pretrained(bart_model)
            num_tokens, _ = model.encoder.embed_tokens.weight.shape
            print('num_tokens', num_tokens)

            model.resize_token_embeddings(
                len(tokenizer.unique_no_split_tokens) + num_tokens)
            encoder = model.encoder
            decoder = model.decoder

            padding_idx = config.pad_token_id
            encoder.embed_tokens.padding_idx = padding_idx

            # if use_recur_pos:
            #     decoder.set_position_embedding(label_ids[0], tag_first)

            _tokenizer = BartTokenizer.from_pretrained(bart_model)

            for token in tokenizer.unique_no_split_tokens:
                if token[:2] == '<<':  # 特殊字符
                    index = tokenizer.convert_tokens_to_ids(
                        tokenizer._base_tokenizer.tokenize(token))
                    if len(index) > 1:
                        raise RuntimeError(f"{token} wrong split")
                    else:
                        index = index[0]
                    assert index >= num_tokens, (index, num_tokens, token)
                    indexes = _tokenizer.convert_tokens_to_ids(
                        _tokenizer.tokenize(token[2:-2]))
                    embed = model.encoder.embed_tokens.weight.data[indexes[0]]
                    for i in indexes[1:]:
                        embed += model.decoder.embed_tokens.weight.data[i]
                    embed /= len(indexes)
                    model.decoder.embed_tokens.weight.data[index] = embed
        else:
            raise RuntimeError("error init!!!!!!!")

        multimodal_encoder = MultiModalBartEncoder(config, encoder,
                                                   tokenizer.img_feat_id,
                                                   tokenizer.cls_token_id)
        return (multimodal_encoder, decoder)

    def __init__(self, config: MultiModalBartConfig, args, bart_model,
                 tokenizer, label_ids):
        super().__init__(config)
        self.config = config
        self.mydevice = torch.device(args.device)

        label_ids = sorted(label_ids)
        multimodal_encoder, share_decoder = self.build_model(
            args, bart_model, tokenizer, label_ids, config)
        causal_mask = torch.zeros(512, 512).fill_(float('-inf'))
        self.causal_mask = causal_mask.triu(diagonal=1)
        self.encoder = multimodal_encoder

        need_tag = True
        self.gcn_on = args.gcn_on
        self.sentinet_on = args.sentinet_on
        self.dep_mode = args.dep_mode
        self.nn_attention_on = args.nn_attention_on
        self.nn_attention_mode = args.nn_attention_mode
        self.gcn_dropout = args.gcn_dropout
        self.gcn_proportion = args.gcn_proportion

        self.decoder = MultiModalBartDecoder_span(
            self.config,
            tokenizer,
            share_decoder,
            tokenizer.pad_token_id,
            label_ids,
            self.causal_mask,
            self.gcn_on,
            need_tag=need_tag,
            only_sc=False
        )
        self.span_loss_fct = Span_loss()

        # ========== 原有模块 ==========
        self.noun_linear = nn.Linear(768, 768)
        self.multi_linear = nn.Linear(768, 768)
        self.att_linear = nn.Linear(768 * 2, 1)
        self.attention = Attention(4, 768, 768)
        self.linear = nn.Linear(768 * 2, 1)
        self.linear2 = nn.Linear(768 * 2, 1)

        self.alpha_linear1 = nn.Linear(768, 768)
        self.alpha_linear2 = nn.Linear(768, 768)

        self.senti_linear = nn.Linear(768, 768)
        self.context_linear = nn.Linear(768, 768)
        self.mix_linear = nn.Linear(768 * 2, 768)
        self.senti_gcn = GCN(768, 768, 768, dropout=self.gcn_dropout)
        self.context_gcn = GCN(768, 768, 768, dropout=self.gcn_dropout)

        self.gat = GAT(768, 768, 0.2, 0.2, n_heads=1)
        self.gat_linear = nn.Linear(768, 768)
        self.pos_embedding = POS_embedding(32, 1)

        self.senti_value_linear = nn.Linear(1, 768)
        self.dep_linear1 = nn.Linear(768, 768)
        self.dep_linear2 = nn.Linear(768, 768)
        self.dep_att_linear = nn.Linear(768 * 2, 1)

        # ========== 对比学习模块 ==========
        self.contrast_proj = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
        self.temperature = nn.Parameter(torch.tensor(0.07))

        # ========== 融合 BLIP-2 caption 的 cross-attention ==========
        self.caption_proj = nn.Linear(768, config.d_model)  # 保证和BART一致
        self.text_proj = nn.Linear(768, config.d_model)

        self.caption_cross_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        # ========== 混合门控 ==========
        self.hybrid_gate = HybridGate(dim=config.d_model)
        self.gate_linear = nn.Linear(config.d_model * 2, config.d_model)

        # ========== Aspect-guided Attention ==========
        self.aspect_attention_on = True
        self.aspect_proj = nn.Linear(config.d_model, config.d_model)
        self.aspect_cross_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

    def get_noun_embed(self,feature,noun_mask):

        noun_mask = noun_mask.to(self.mydevice)  # 确保 noun_mask 在正确的设备上

        noun_num = [x.cpu().numpy().tolist().count(1) for x in noun_mask]
        # noun_position=[np.where(np.array(x)==1)[0].tolist() for x in noun_mask]
        noun_position=[np.where(np.array(x.cpu())==1)[0].tolist() for x in noun_mask]

        for i,x in enumerate(noun_position):
            assert len(x)==noun_num[i]
        max_noun_num = max(noun_num)

        # pad
        for i,x in enumerate(noun_position):
            if len(x)<max_noun_num:
                noun_position[i]+=[0]*(max_noun_num-len(x))


        noun_position=torch.tensor(noun_position).to(self.mydevice)

        noun_embed=torch.zeros(feature.shape[0],max_noun_num,feature.shape[-1]).to(self.mydevice)
        for i in range(len(feature)):
            noun_embed[i]=torch.index_select(feature[i],dim=0,index=noun_position[i])
            noun_embed[i,noun_num[i]:]=torch.zeros(max_noun_num-noun_num[i],feature.shape[-1])
        return noun_embed

    def prepare_state(
            self,
            input_ids,
            image_features,
            noun_mask,
            attention_mask=None,
            dependency_matrix=None,
            sentiment_value=None,
            caption_features=None,  # 新增 caption 输入
            pos_ids=None,
            raw_token_ids=None,
            aspect_ids=None,  # 新增方面输入
            first=None
    ):
        # ==================== 基础编码器 ====================
        enc_dict = self.encoder(
            input_ids=input_ids,
            image_features=image_features,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )
        encoder_outputs = enc_dict.last_hidden_state  # [batch, seq_len, 768]
        hidden_states = enc_dict.hidden_states
        encoder_mask = attention_mask
        src_embed_outputs = hidden_states[0]

        # ==================== 图像-文本混合注意力门控 ====================
        img_feats = encoder_outputs[:, :51]  # [batch, 51, 768]
        text_feats = encoder_outputs[:, 51:]  # [batch, text_len, 768]

        # 使用混合门控 cross-attention
        attn_output, _ = self.hybrid_gate_attention(
            text_feats=text_feats,
            img_feats=img_feats
        )
        # 残差融合
        gated_text_feats = text_feats + attn_output
        encoder_outputs = torch.cat([img_feats, gated_text_feats], dim=1)

        # ==================== Caption cross-attention ====================
        if caption_features is not None:
            text_proj = self.text_proj(gated_text_feats)  # [batch, text_len, d_model]
            caption_proj = self.caption_proj(caption_features)  # [batch, cap_len, d_model]

            cap_attn_out, _ = self.caption_cross_attn(
                query=text_proj,
                key=caption_proj,
                value=caption_proj,
                need_weights=False
            )
            gated_text_feats = gated_text_feats + cap_attn_out
            encoder_outputs = torch.cat([img_feats, gated_text_feats], dim=1)

        # ==================== Aspect-guided Attention ====================
        if self.aspect_attention_on and aspect_ids is not None:
            aspect_embed = self.aspect_proj(aspect_ids)  # [batch, aspect_len, d_model]

            aspect_attn_out, _ = self.aspect_cross_attn(
                query=aspect_embed,
                key=gated_text_feats,
                value=gated_text_feats,
                need_weights=False
            )
            # 将 aspect 信息注入文本特征
            gated_text_feats = gated_text_feats + aspect_attn_out
            encoder_outputs = torch.cat([img_feats, gated_text_feats], dim=1)

        # ==================== 名词注意力 ====================
        if self.nn_attention_on:
            noun_embed = self.get_noun_embed(encoder_outputs, noun_mask)
            encoder_outputs = self.noun_attention(encoder_outputs, noun_embed, mode=self.nn_attention_mode)

        # ==================== GCN ====================
        mix_feature = None
        if self.gcn_on:
            if self.sentinet_on:
                mix_feature = self.multimodal_GCN(
                    encoder_outputs, dependency_matrix, attention_mask, noun_mask, sentiment_value
                )
            else:
                mix_feature = self.multimodal_GCN(
                    encoder_outputs, dependency_matrix, attention_mask, noun_mask
                )

        # ==================== 返回状态 ====================
        state = BartState(
            encoder_outputs,
            encoder_mask,
            input_ids[:, 51:],  # 文本部分
            first,
            src_embed_outputs,
            mix_feature
        )
        return state

    def noun_attention(self,encoder_outputs,noun_embed,mode='multi-head'):
        if mode=='cat':
            multi_features_rep = encoder_outputs.unsqueeze(2).repeat(1, 1, noun_embed.shape[1], 1)
            noun_features_rep = noun_embed.unsqueeze(1).repeat(1, encoder_outputs.shape[1], 1, 1)
            noun_features_rep = self.noun_linear(noun_features_rep)
            multi_features_rep = self.multi_linear(multi_features_rep)
            concat_features = torch.tanh(torch.cat([noun_features_rep, multi_features_rep], dim=-1))
            att = torch.softmax(self.att_linear(concat_features).squeeze(-1), dim=-1)
            att_features = torch.matmul(att, noun_embed)

            alpha = torch.sigmoid(self.linear(torch.cat([self.alpha_linear1(encoder_outputs), self.alpha_linear2(att_features)], dim=-1)))
            alpha = alpha.repeat(1, 1, 768)

            encoder_outputs = torch.mul(1-alpha, encoder_outputs) + torch.mul(alpha, att_features)

            return encoder_outputs
        elif mode=='none':
            return encoder_outputs
        elif mode=='multi-head':
            # 多头注意力
            att_features=self.attention(encoder_outputs,noun_embed,noun_embed)
            alpha = torch.sigmoid(self.linear(torch.cat([encoder_outputs, att_features], dim=-1)))
            alpha = alpha.repeat(1, 1, 768)
            encoder_outputs = torch.mul(1 - alpha, encoder_outputs) + torch.mul(alpha, att_features)
            return encoder_outputs
        elif mode=='cos_':
            multi_features_rep = encoder_outputs.unsqueeze(1).repeat(1, noun_embed.shape[1], 1,1)
            noun_features_rep = noun_embed.unsqueeze(2).repeat(1, 1,encoder_outputs.shape[1], 1)
            att=torch.cosine_similarity(multi_features_rep,noun_features_rep,dim=-1)
            att=att.max(1)[1]
            att_features=torch.zeros(encoder_outputs.shape).to(self.mydevice)
            for i in range(noun_embed.shape[0]):
                att_features[i]=torch.index_select(noun_embed[i],0,att[i])

            alpha = torch.sigmoid(self.linear(torch.cat([encoder_outputs, att_features], dim=-1)))
            alpha = alpha.repeat(1, 1, 768)
            encoder_outputs = torch.mul(alpha, encoder_outputs) + torch.mul(1-alpha, att_features)
            return encoder_outputs

    def multimodal_GCN(self,encoder_outputs,dependency_matrix,attention_mask,noun_mask,sentiment_value=None,threshold=0.8,dropout=0.8):
        # 多模态依赖矩阵
        new_dependency_matrix=torch.zeros([encoder_outputs.shape[0],encoder_outputs.shape[1],encoder_outputs.shape[1]],dtype=torch.float).to(encoder_outputs.device)
        img_feature=encoder_outputs[:,:51,:]
        text_feature=encoder_outputs[:,51:,:]

        # dep_list = ['text_cosine', 'text_cat_sim', 'text_cos_img_noun_sim']
        # 根据不同的模式计算依赖矩阵
        if self.dep_mode=='text_cosine':
            # 以token之间的相似度作为依赖值
            text_feature_extend1 = text_feature.unsqueeze(1).repeat(1, text_feature.shape[1], 1, 1)
            text_feature_extend2 = text_feature.unsqueeze(2).repeat(1, 1, text_feature.shape[1], 1)
            text_sim = torch.cosine_similarity(text_feature_extend1, text_feature_extend2, dim=-1)
            new_dependency_matrix[:, 51:, 51:] = dependency_matrix * text_sim
        elif self.dep_mode=='text_cat_sim':
            text_feature_extend1 = text_feature.unsqueeze(1).repeat(1, text_feature.shape[1], 1, 1)
            text_feature_extend2 = text_feature.unsqueeze(2).repeat(1, 1, text_feature.shape[1], 1)
            text_feature_extend1=self.dep_linear1(text_feature_extend1)
            text_feature_extend2=self.dep_linear2(text_feature_extend2)
            att=torch.softmax(self.dep_att_linear(torch.tanh(torch.cat(
                [text_feature_extend1,text_feature_extend2],dim=-1
            ))).squeeze(-1),dim=-1)
            new_dependency_matrix[:, 51:, 51:] = dependency_matrix * att
        elif self.dep_mode=='text_cos_img_noun_sim':
            # 计算图像patch和文本token的关联度作为依赖矩阵中图片的值
            img_feature_extend=img_feature.unsqueeze(2).repeat(1,1,text_feature.shape[1],1)
            text_feature_extend=text_feature.unsqueeze(1).repeat(1,img_feature.shape[1],1,1)
            sim=torch.cosine_similarity(img_feature_extend,text_feature_extend,dim=-1)

            # 图像只与名词挂钩
            noun_mask=noun_mask[:,51:].unsqueeze(1).repeat(1,sim.shape[1],1)
            sim=sim*noun_mask
            new_dependency_matrix[:,:51,51:]=sim
            new_dependency_matrix[:,51:,:51]=torch.transpose(sim,1,2)

            # 以token之间的相似度作为依赖值
            text_feature_extend1 = text_feature.unsqueeze(1).repeat(1, text_feature.shape[1], 1, 1)
            text_feature_extend2 = text_feature.unsqueeze(2).repeat(1, 1, text_feature.shape[1], 1)
            text_sim = torch.cosine_similarity(text_feature_extend1, text_feature_extend2, dim=-1)
            new_dependency_matrix[:, 51:, 51:] = dependency_matrix * text_sim

        # new_dependency_matrix[:,51:,51:]=dependency_matrix
        # 设置对角线为 1
        for i in range(new_dependency_matrix.shape[1]):
            new_dependency_matrix[:,i,i]=1

        # GCN部分
        context_dependency_matrix = new_dependency_matrix.clone().detach()

        # 填充图像区域情感值
        if self.sentinet_on:
            sentiment_value=nn.ZeroPad2d(padding=(51,0,0,0))(sentiment_value)
            sentiment_value =sentiment_value.unsqueeze(-1)
            sentiment_feature=self.senti_value_linear(sentiment_value)
            context_feature = self.context_linear(encoder_outputs+sentiment_feature)
            context_feature = self.context_gcn(context_feature, context_dependency_matrix, attention_mask)
        else:
            context_feature=self.context_gcn(encoder_outputs,context_dependency_matrix,attention_mask)
        mix_feature = self.gcn_proportion*context_feature + encoder_outputs

        return mix_feature

    def hybrid_gate_attention(self, text_feats, img_feats):
        """
        融合图像和文本特征的混合门控注意力
        text_feats: [batch, text_len, dim]
        img_feats:  [batch, img_len, dim]
        """
        # text_feats 投影到 d_model 如果需要
        attn_output, attn_weights = self.caption_cross_attn(
            query=text_feats, key=img_feats, value=img_feats
        )

        # 用 gated_output 融合
        gated_output = self.hybrid_gate(
            text_feat=text_feats,
            visual_feat=attn_output,
            attention_weights=attn_weights
        )

        return gated_output, attn_weights

    def forward(
            self,
            input_ids,
            image_features,
            sentiment_value,
            noun_mask,
            attention_mask=None,
            dependency_matrix=None,
            aesc_infos=None,
            caption_features=None,  # 新增 caption 输入
            encoder_outputs: Optional[Tuple] = None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
    ):
        # ==================== 准备状态 ====================
        state = self.prepare_state(
            input_ids=input_ids,
            image_features=image_features,
            noun_mask=noun_mask,
            attention_mask=attention_mask,
            dependency_matrix=dependency_matrix,
            sentiment_value=sentiment_value,
            caption_features=caption_features
        )

        # ==================== Span 预测 ====================
        spans, span_mask = [
            aesc_infos['labels'].to(input_ids.device),
            aesc_infos['masks'].to(input_ids.device)
        ]
        logits = self.decoder(spans, state, sentiment_value)
        task_loss = self.span_loss_fct(spans[:, 1:], logits, span_mask[:, 1:])

        # ==================== 对比学习 ====================
        real_encoder_outputs = state.encoder_output  # [batch, seq_len, dim]
        if real_encoder_outputs.size(1) < 51:
            raise ValueError(f"Encoder outputs sequence length {real_encoder_outputs.size(1)} < 51")

        text_feats = real_encoder_outputs[:, 51:].mean(dim=1)  # 文本平均
        img_feats = real_encoder_outputs[:, :51].mean(dim=1)  # 图像平均

        text_feats = self.contrast_proj(text_feats)
        img_feats = self.contrast_proj(img_feats)

        logits_contrast = torch.matmul(text_feats, img_feats.T) * torch.exp(self.temperature)
        labels = torch.arange(logits_contrast.size(0)).to(self.mydevice)
        contrast_loss = (F.cross_entropy(logits_contrast, labels) + F.cross_entropy(logits_contrast.T, labels)) / 2

        # ==================== 总损失 ====================
        total_loss = task_loss + 0.2 * contrast_loss
        return total_loss


class BartState(State):
    def __init__(self, encoder_output, encoder_mask, src_tokens, first,
                 src_embed_outputs,mix_feature):
        super().__init__(encoder_output, encoder_mask)
        self.past_key_values = None
        self.src_tokens = src_tokens
        self.first = first
        self.src_embed_outputs = src_embed_outputs
        self.mix_feature=mix_feature

    def reorder_state(self, indices: torch.LongTensor):
        super().reorder_state(indices)
        self.src_tokens = self._reorder_state(self.src_tokens, indices)
        if self.first is not None:
            self.first = self._reorder_state(self.first, indices)
        self.src_embed_outputs = self._reorder_state(self.src_embed_outputs,
                                                     indices)

        if self.mix_feature is not None:
            self.mix_feature = self._reorder_state(self.mix_feature,
                                                         indices)
        if self.past_key_values is not None:
            new = []
            for layer in self.past_key_values:
                new_layer = {}
                for key1 in list(layer.keys()):
                    new_layer_ = {}
                    for key2 in list(layer[key1].keys()):
                        if layer[key1][key2] is not None:
                            layer[key1][key2] = self._reorder_state(
                                layer[key1][key2], indices)
                            # print(key1, key2, layer[key1][key2].shape)
                        new_layer_[key2] = layer[key1][key2]
                    new_layer[key1] = new_layer_
                new.append(new_layer)
            self.past_key_values = new




class Attention(nn.Module) :
    def __init__(self, num_attention_heads, input_size, hidden_size):
        super(Attention, self).__init__()
        if hidden_size % num_attention_heads != 0 :
            raise ValueError(
                "the hidden size %d is not a multiple of the number of attention heads"
                "%d" % (hidden_size, num_attention_heads)
            )

        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = hidden_size

        self.key_layer = nn.Linear(input_size, hidden_size)
        self.query_layer = nn.Linear(input_size, hidden_size)
        self.value_layer = nn.Linear(input_size, hidden_size)

    def trans_to_multiple_heads(self, x):
        new_size = x.size()[ : -1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_size)
        return x.permute(0, 2, 1, 3)

    def forward(self, q,k,v):
        key = self.key_layer(k)
        query = self.query_layer(q)
        value = self.value_layer(v)

        key_heads = self.trans_to_multiple_heads(key)
        query_heads = self.trans_to_multiple_heads(query)
        value_heads = self.trans_to_multiple_heads(value)

        attention_scores = torch.matmul(query_heads, key_heads.permute(0, 1, 3, 2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_probs = F.softmax(attention_scores, dim = -1)

        context = torch.matmul(attention_probs, value_heads)
        context = context.permute(0, 2, 1, 3).contiguous()
        new_size = context.size()[ : -2] + (self.all_head_size , )
        context = context.view(*new_size)
        return context


from spacy.lang.en.tag_map import TAG_MAP
from pytorch_transformers.modeling_bert import BertSelfAttention,BertConfig
'''
词性特征表示
'''
class POS_embedding(nn.Module):
    def __init__(self,pos_embedding_size=32,pos_att_head=1):
        super(POS_embedding, self).__init__()
        self.tag_map = {tag: i for i, tag in enumerate(TAG_MAP.keys(), 1)}  # Convert to tag -> id
        self.tag_map["<pad>"] = 0
        self.embeddings = nn.Embedding(len(self.tag_map), pos_embedding_size)
        pos_attention_config = BertConfig(hidden_size=pos_embedding_size, num_attention_heads=pos_att_head)
        self.pos_attention = BertSelfAttention(pos_attention_config)


    def forward(self,pos_ids):
        attention_mask = torch.ones_like(pos_ids)
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        pos_output = self.embeddings(pos_ids)
        pos_output = self.pos_attention(pos_output, extended_attention_mask)[0]
        return pos_output

# 新加混合注意力门控模块
class HybridGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, text_feat, visual_feat, attention_weights):
        """
        text_feat: [batch, text_len, dim]
        visual_feat: [batch, text_len, dim]
        attention_weights: [batch, text_len, img_len]
        """
        # 动态获取img_len
        img_len = attention_weights.size(-1)

        # 平均图像位置维度
        attn_scores = attention_weights.mean(dim=-1, keepdim=True)  # [batch, text_len, 1]

        # 门控系数生成
        combined = torch.cat([text_feat, visual_feat], dim=-1)
        gate = self.gate_net(combined)  # [batch, text_len, dim]

        return gate * attn_scores