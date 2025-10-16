import time
import librosa
import shutil
import sys
sys.path.append("../")
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1" 

from whisper_live.streaming_faster_whisper import StreamingFasterWhisper
import logging 
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO) 

class SegmentPrinter:
    def __init__(self):
        self.completed_segments = []  # 已完成段落文本
        self.last_partial_text = ""   # 上一次显示的临时文本

    def clear_line(self):
        cols = shutil.get_terminal_size((80, 20)).columns
        sys.stdout.write("\r" + " " * cols + "\r")

    def print_segment(self, segment):
        start = segment['start']
        end = segment['end']
        text = segment['text']

        if segment['completed']:
            # 清除最后一行的partial（防止残留）
            self.clear_line()
            # 存入已完成
            self.completed_segments.append(f"[{start}s - {end}s]: {text}")
            # 重新打印全部已完成内容 + 换行
            sys.stdout.write("\033[2J\033[H")  # 清屏并回到顶部（更整洁）
            for line in self.completed_segments:
                print(line)
            sys.stdout.flush()
        else:
            # 实时更新最后一行
            self.clear_line()
            sys.stdout.write(f"[{start}s - {end}s]: {text}")
            sys.stdout.flush()
            self.last_partial_text = text

def stream_audio_and_transcribe(model, audio_file, chunk_size=16000):
    """
    Stream audio in chunks and transcribe using the faster-whisper model.

    Args:
        model (WhisperModel): Initialized faster-whisper model.
        audio_file (str): Path to the audio file to transcribe.
        chunk_size (int): Number of samples per chunk (default is 16000, i.e., 1 second at 16kHz).
    """
    print("Starting transcription...")
    
    # Read the audio file
    audio_data, sample_rate = librosa.load(audio_file, sr=16000, mono=True)

    # Process audio in chunks
    num_chunks = len(audio_data) // chunk_size
    
    total_audio_time = len(audio_data) / 16000  # 秒
    start_time = time.time()
    first_token_time = None
    total_model_time = 0.0

    for i in range(num_chunks):
        start = i * chunk_size
        end = start + chunk_size
        chunk = audio_data[start:end]
        
        chunk_start = time.time()
        # Perform transcription
        segments = model.streaming_process(chunk, is_final=(i==num_chunks-1))
        
        if len(segments)>0 and first_token_time is None:
            first_token_time = time.time() - start_time
        
        total_model_time += time.time() - chunk_start
        
        for segment in segments:  
            SegmentPrinter().print_segment(segment)

    print("\n✅ Transcription completed.")
    total_elapsed = time.time() - start_time
    rtf = total_model_time / total_audio_time
    print(f"⏱️ 首 token 延迟: {first_token_time:.3f} 秒")
    print(f"⚡ 实时率 (RTF): {rtf:.3f}")
    print(f"🕒 总耗时: {total_elapsed:.3f} 秒, 音频时长: {total_audio_time:.3f} 秒")

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Stream audio in chunks and transcribe using faster-whisper."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="large-v3-turbo",
        help="Name of the faster-whisper model (default: large-v3-turbo)"
    )
    parser.add_argument(
        "--audio",
        type=str,
        default="../assets/jfk.flac",
        help="Path to the input audio file"
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=16000,
        help="Number of samples per chunk (default: 16000)"
    )
    args = parser.parse_args()
    # Path to your audio file
    audio_file = args.audio  # replace with your audio file path
    model = StreamingFasterWhisper(args.model)  

    # Call the streaming transcription function
    stream_audio_and_transcribe(model, audio_file)

if __name__ == "__main__":
    main()