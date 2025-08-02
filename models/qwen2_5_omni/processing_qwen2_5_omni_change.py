import torch
import logging
import re
from typing import Optional, Union

import numpy as np
from itertools import tee
from ...feature_extraction_utils import BatchFeature
from ...image_utils import ImageInput
from ...processing_utils import ImagesKwargs, ProcessingKwargs, ProcessorMixin, Unpack, VideosKwargs
from ...tokenization_utils_base import AudioInput, PreTokenizedInput, TextInput,TextInputs
from ...video_utils import VideoInput, make_batched_videos
from torch.nn.utils.rnn import pad_sequence

class Qwen2_5_OmniVideosKwargs(VideosKwargs):
    fps: Optional[list[int]] = None
    use_audio_in_video: Optional[bool] = None
    seconds_per_chunk: Optional[float] = None
    position_id_per_seconds: Optional[int] = None
    min_pixels: Optional[int]
    max_pixels: Optional[int]
    patch_size: Optional[int]
    temporal_patch_size: Optional[int]
    merge_size: Optional[int]


class Qwen2_5_OmniImagesKwargs(ImagesKwargs):
    min_pixels: Optional[int]
    max_pixels: Optional[int]
    patch_size: Optional[int]
    temporal_patch_size: Optional[int]
    merge_size: Optional[int]


class Qwen2_5OmniProcessorKwargs(ProcessingKwargs, total=False):
    videos_kwargs: Qwen2_5_OmniVideosKwargs
    images_kwargs: Qwen2_5_OmniImagesKwargs
    _defaults = {
        "text_kwargs": {
            "padding": False,
            "padding_side": "left",
        },
        "videos_kwargs": {
            "seconds_per_chunk": 2.0,
            "position_id_per_seconds": 25,
            "use_audio_in_video": False,
            "min_pixels": 128 * 28 * 28,
            "max_pixels": 768 * 28 * 28,
        },
        "audio_kwargs": {
            "sampling_rate": 16000,
            "padding": "max_length",
            "return_attention_mask": True,
        },
    }


class Qwen2_5OmniProcessor(ProcessorMixin):
    r"""
    Constructs a Qwen2.5Omni processor.
    [`Qwen2_5OmniProcessor`] offers all the functionalities of [`Qwen2VLImageProcessor`], [`WhisperFeatureExtractor`], and [`Qwen2TokenizerFast`]. See the
    [`~Qwen2_5OmniProcessor.__call__`] and [`~Qwen2_5OmniProcessor.decode`] for more information.

    Args:
        image_processor ([`Qwen2VLImageProcessor`], *optional*):
            The image processor.
        video_processor ([`Qwen2VLVideoProcessor`], *optional*):
            The video processor.
        feature_extractor ([`WhisperFeatureExtractor`], *optional*):
            The audio feature extractor.
        tokenizer ([`Qwen2TokenizerFast`], *optional*):
            The text tokenizer.
        chat_template (`Optional[str]`, *optional*):
            The Jinja template to use for formatting the conversation. If not provided, the default chat template is used.
    """

    attributes = ["image_processor", "video_processor", "feature_extractor", "tokenizer"]
    image_processor_class = "Qwen2VLImageProcessor"
    video_processor_class = "Qwen2VLVideoProcessor"
    feature_extractor_class = "WhisperFeatureExtractor"
    tokenizer_class = ("Qwen2Tokenizer", "Qwen2TokenizerFast")

    def __init__(
        self, image_processor=None, video_processor=None, feature_extractor=None, tokenizer=None, chat_template=None
    ):
        super().__init__(image_processor, video_processor, feature_extractor, tokenizer, chat_template=chat_template)
        self.image_token = self.tokenizer.image_token
        self.audio_token = self.tokenizer.audio_token
        self.answer_audio_token = "<|box_end|>"
        self.video_token = self.tokenizer.video_token
        self.vision_bos_token = self.tokenizer.vision_bos_token
        self.vision_eos_token = self.tokenizer.vision_eos_token
        self.audio_bos_token = self.tokenizer.audio_bos_token
        self.audio_eos_token = self.tokenizer.audio_eos_token

    def __call__(
        self,
        text: Union[TextInput, PreTokenizedInput, list[TextInput], list[PreTokenizedInput]] = None,
        images: ImageInput = None,
        videos: VideoInput = None,
        audio: AudioInput = None,
        audio_codes: AudioInput = None,
        codec_hidden:AudioInput = None, # list(d,t)
        is_train :bool=False,
        thinker_labels_list:TextInputs = None,
        thinker_gen_list:TextInputs = None,
        **kwargs: Unpack[Qwen2_5OmniProcessorKwargs],
    ) -> BatchFeature:

        if text is None:
            raise ValueError("You need to specify either a `text` input to process.")

        output_kwargs = self._merge_kwargs(
            Qwen2_5OmniProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        if audio is not None:
            output_kwargs["audio_kwargs"]["padding"] = "max_length"  # Support "max_length" padding only here
            audio_inputs = self.feature_extractor(audio, **output_kwargs["audio_kwargs"]) # whisper extractor 
            audio_inputs["thinker_feature_attention_mask"] = audio_inputs.pop(
                "attention_mask"
            )  
            audio_inputs["thinker_input_features"] = audio_inputs.pop(
                "input_features"
            )  
            input_lengths = (audio_inputs["thinker_feature_attention_mask"].sum(-1) - 1) // 2 + 1
            audio_lengths_base = ((input_lengths - 2) // 2 + 1).tolist()

            # 使用 tee 拷贝两个迭代器副本，分别用于 thinker gen 和 thinker train 
            audio_lengths, audio_lengths_thinker_gen = tee(iter(audio_lengths_base), 2)
        else:
            
            audio_inputs = {}
            audio_lengths = iter([])
   
        if audio_codes is not None:
            audio_codes_lengths = iter(code.shape[-1] for code in audio_codes)

        if not isinstance(text, list):
            text = [text]

        
        talker_text,thinker_train_text,thinker_gen_text = self.replace_multimodal_special_tokens(
            text,
            audio_lengths,
            audio_lengths_thinker_gen,
            image_grid_thw=None,
            video_grid_thw=None,
            video_second_per_grid=None,
            use_audio_in_video=False,
            position_id_per_seconds=None,
            seconds_per_chunk=None,
            audio_codes_lengths=audio_codes_lengths,
            is_train=is_train,
        ) 
     
        thinker_gen_inputs = self.tokenizer(thinker_gen_text,**output_kwargs["text_kwargs"])
        talker_inputs = self.tokenizer(talker_text, **output_kwargs["text_kwargs"])
        thinker_labels = self.tokenizer(thinker_labels_list,**output_kwargs["text_kwargs"])
        
        thinker_gen_inputs = {f"thinker_{k}": v for k, v in thinker_gen_inputs.items()}
        thinker_labels = {f"thinker_{k}": v for k, v in thinker_labels.items()}
        
        codec_pad_value = 8292 # talker.codec_pad_token  

        audio_codes_padded = pad_sequence(audio_codes, batch_first=True, padding_value=codec_pad_value)  # (B, T_max)
        codec_hidden_padded = pad_sequence(codec_hidden, batch_first=True, padding_value=0.0) 
        
        talker_codec_len = torch.tensor([codec.size(0) for codec in codec_hidden],dtype=torch.long).to(thinker_labels['thinker_input_ids'].device)
    
        talker_labels =  audio_codes_padded  # 确保长度 = talker_inputs['talker_input_ids'].size(1)

        thinker_labels =  thinker_labels['thinker_input_ids']
        
        training_data = {
            **audio_inputs,
            "input_ids":thinker_gen_inputs['thinker_input_ids'],
            "attention_mask":thinker_gen_inputs['thinker_attention_mask'],
            "talker_labels": talker_labels,
            "thinker_labels": thinker_labels,
            "talker_codec_hidden": codec_hidden_padded,
            "talker_codec_len": talker_codec_len,
        }
        return BatchFeature(data=training_data, tensor_type=kwargs.get("return_tensors"))
        
    def total_and_first(self,input_ids,target_token=None):
        

        match = (input_ids == target_token) 

        # 每个 sample 中的出现AUDIO_ANSWER的次数
        count_per_sample = match.sum(dim=1)  # shape: (B,)

        # 为找第一次出现的 index，先设一个 mask
        # 如果某行没有出现该 token，则置为 T（即 max index）
        seq_len = input_ids.size(1)
        index_tensor = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)  # shape: (1, T)
        index_tensor = index_tensor.expand_as(input_ids)  # shape: (B, T)

        # 使用一个大值 mask 掉未匹配位置
        masked_index = torch.where(match, index_tensor, torch.full_like(index_tensor, fill_value=seq_len))
        first_pos = masked_index.min(dim=1).values  # shape: (B,)

        # 对于没出现过 target token 的情况，first_pos == seq_len，我们可以设为 -1
        first_pos = torch.where(count_per_sample > 0, first_pos, torch.full_like(first_pos, -1))
        
        return first_pos,count_per_sample
    
    def replace_multimodal_special_tokens(
        self,
        text,
        audio_lengths,
        audio_lengths_thinker_gen,
        image_grid_thw,
        video_grid_thw,
        video_second_per_grid,
        use_audio_in_video,
        position_id_per_seconds,
        seconds_per_chunk,
        audio_codes_lengths=None,
        is_train=False,
    ):

        processed_talker_text = []
        processed_thinker_train_text = []
        processed_thinker_gen_text = []
        for sample in text:# 这个text 数量是多少？ 是否会超过迭代器的数量？ 
            if sample.startswith("\n"):
                sample = sample[1:]
            positions = []
            special_tokens = [re.escape(tok) for tok in [self.audio_token, self.image_token, self.video_token,self.answer_audio_token]]
            pattern = "|".join(special_tokens)
            positions = sorted([(match.start(), match.group()) for match in re.finditer(pattern, sample)])
            positions.sort(key=lambda x: x[0])
          
            thinker_train_sample = self.remove_audio_placeholder(sample)  # 舍弃掉 assistant 中的 <|AUDIO_ANSWER|>
            #thinker_gen_sample = self.truncate_from_last_assistant(thinker_train_sample) # 只保留assistant，GT answer舍弃，跟推理时一样。

            thinker_gen_sample = self.truncate_from_first_assistant(thinker_train_sample)
            
            if not thinker_gen_sample.endswith("\n"):
                thinker_gen_sample+= "\n"
            
            for _, special_token in positions:
                if special_token == self.audio_token: # <|AUDIO|>
                    try:
                        thinker_audio_len_train = next(audio_lengths) # 这一句报错
                        thinker_audio_len_gen= next(audio_lengths_thinker_gen)
                      
                    except StopIteration:
                        raise ValueError("audio_lengths 提前耗尽，检查是否与 text 长度匹配")
                    
                    thinker_train_sample = thinker_train_sample.replace(self.audio_token, self.audio_token * thinker_audio_len_train) 
                  
                    thinker_gen_sample = thinker_gen_sample.replace(self.audio_token, self.audio_token * thinker_audio_len_gen)
                
                
                elif special_token == self.answer_audio_token:   # <|AUDIO_ANSWER|>
                    try:
                        repeat_n_code = next(audio_codes_lengths)
                    except StopIteration:
                        raise ValueError("audio_codes 提前耗尽")
                        
                    talker_sample = sample.replace(self.answer_audio_token, self.answer_audio_token *repeat_n_code )

            processed_talker_text.append(talker_sample)
            processed_thinker_train_text.append(thinker_train_sample)
            processed_thinker_gen_text.append(thinker_gen_sample)
            
        return processed_talker_text,processed_thinker_train_text, processed_thinker_gen_text
    
    def remove_audio_placeholder(self,text: str) -> str:
        # match到 \n<|audio_bos|><|box_end|><|audio_eos|> 序列，移除掉，thinker inputs不需要这个序列
        pattern = r'\n<\|audio_bos\|>(<\|box_end\|>)+<\|audio_eos\|>\n'
     
        cleaned_text = re.sub(pattern, '', text)
        return cleaned_text
    
    def truncate_from_last_assistant(self,text):
        matches = list(re.finditer(r'<\|im_start\|>assistant', text))
        if matches:
            last_match_end = matches[-1].end()
            return text[:last_match_end]   # 保留最后一次 <|im_start|>assistant , 这样thinker才能吐字。
        else:
            return text
    
    def truncate_from_first_assistant(self,text):
        matches = list(re.finditer(r'<\|im_start\|>assistant', text))
        if matches:
            last_match_end = matches[0].end()
            return text[:last_match_end]   # 保留最后一次 <|im_start|>assistant , 这样thinker才能吐字。
        else:
            return text
    
    def get_chunked_index(self, token_indices: np.ndarray, tokens_per_chunk: int) -> list[tuple[int, int]]:
        """
        Splits token index list into chunks based on token value ranges.

        Given a list of token indices, returns a list of (start, end) index tuples representing
        slices of the list where the token values fall within successive ranges of `t_ntoken_per_chunk`.

        For example, if `t_ntoken_per_chunk` is 1000, the function will create chunks such that:
        - the first chunk contains token values < 1000,
        - the second chunk contains values >= 1000 and < 2000, and so on.

        Parameters:
            token_indices (`np.ndarray`): A monotonically increasing list of token index values.
            t_ntoken_per_chunk (`int`): Number of tokens per chunk (used as the chunk size threshold).

        Returns:
            `list[tuple[int, int]]`: A list of tuples, each representing the start (inclusive)
                                and end (exclusive) indices of a chunk in `token_indices`.
        """

        def _iter():
            i, start_idx = 0, 0  # skip bos token
            current_chunk = 1
            while i < len(token_indices):  # skip eos token
                if token_indices[i] >= current_chunk * tokens_per_chunk:
                    yield (start_idx, i)
                    start_idx = i
                    current_chunk += 1
                i += 1
            yield (start_idx, len(token_indices))

        return list(_iter())

    def batch_decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to Qwen2TokenizerFast's [`~PreTrainedTokenizer.batch_decode`]. Please
        refer to the docstring of this method for more information.
        """
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to Qwen2TokenizerFast's [`~PreTrainedTokenizer.decode`]. Please refer to
        the docstring of this method for more information.
        """
        return self.tokenizer.decode(*args, **kwargs)

    def apply_chat_template(self, conversations, chat_template=None, **kwargs):
        if isinstance(conversations[0], dict):
            conversations = [conversations]
        for conversation in conversations:
            if (
                conversation[0]["role"] != "system"
                or conversation[0]["content"][0]["text"]
                != "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
            ): 
                logging.warning(
                    "System prompt modified, audio output may not work as expected. "
                    + "Audio output mode only works when using default system prompt 'You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.'"
                )
        return super().apply_chat_template(conversations, chat_template, **kwargs)

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        feature_extractor_input_names = self.feature_extractor.model_input_names
        image_processor_input_names = self.image_processor.model_input_names
        return list(
            dict.fromkeys(
                tokenizer_input_names
                + feature_extractor_input_names
                + image_processor_input_names
                + ["feature_attention_mask"]
                + ["video_second_per_grid"]
            )
        )


__all__ = ["Qwen2_5OmniProcessor"]
