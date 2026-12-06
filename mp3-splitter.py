import soundfile as sf
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

def split_audio(file_path: str|Path, *, max_chunk_duration: float|None=None, num_chunks: int|None=None, time_start: float=0, time_end: float|None=None, SILENCE_THRESHOLD: float=-60, SILENCE_MIN_DURATION: float=0.15, RMS_MOVING_AVG: int|None=None, dBFS_FLOOR: float=-120):
    """
    Splits an mp3 audio file containing speech into a number of individual mp3 chunks. The splits are optimized to avoid splitting during a word. The user may trim the mp3 file prior to splitting.
    
    Args:
        max_chunk_duration: Maximum duration of each chunk. Float value in seconds.
        num_chunks: Number of maximum individual chunks. Integer value. If the value specified here is less than what is required due to the value of max_chunk_duration, the latter overrules.
                
        time_start: Start time of trimmed audio slice. Float value in seconds.
        time_end: End time of trimmed audio slice. Float value in seconds.
        TODO: add prefix to output files

        SILENCE_THRESHOLD: Definition of max sound intensity for silent periods. Float value in decibels relative to full scale defaulting to -60 dBFS.
        SILENCE_MIN_DURATION: Minimum duration of silence that will be considered for potential splitting. Float value in seconds defaulting to 0.15.
        RMS_MOVING_AVG: Number of samples used for moving average when calculating root mean square (rms). Integer value defaulting to sample_rate/100.
        dBFS_FLOOR: The minimum RMS amplitude used to prevent log10(0) when converting digital audio signal to dBFS. Float value in decibels relative to full scale defaulting to -120 dBFS.

        TODO: add algorithm parameters here
        
    Returns: 
        Individual chunks of mp3 files numbered as "_1", "_2", etc.
    """
    if (max_chunk_duration is None) and (num_chunks is None):
        raise ValueError('Either max_chunk_duration or num_chunks must be specified.')
    
    if (num_chunks is not None) and (num_chunks<=1):
        raise ValueError('If num_chunks is specified, the value must be at least 2.')

    # unpack audio file
    audio, sample_rate = _load_file(file_path)

    # trim and convert audio signal to dBFS
    audio_slice_dBFS, t_slice = _process_audio(audio, sample_rate, time_start=time_start, time_end=time_end, RMS_MOVING_AVG=RMS_MOVING_AVG, dBFS_FLOOR=dBFS_FLOOR) # trim and convert to dB
    audio_duration = len(audio_slice_dBFS) / sample_rate
    if (max_chunk_duration is not None) and (max_chunk_duration >= audio_duration):
        raise ValueError(f'{max_chunk_duration=}. Value must be less than {audio_duration=}.')

    # find all periods below silence threshold
    silence_min_duration_idxs = int(SILENCE_MIN_DURATION*sample_rate)
    silence_starts, silence_lengths = _count_below_threshold(audio_slice_dBFS, SILENCE_THRESHOLD, silence_min_duration_idxs)
    print(f"---------------------------------\nNumber of potential splits: {len(silence_starts)}")

    # TODO: implement splitter algorithms

    # TODO: split and output mp3 chunks

    print("I've arrived at the bottom.")
    return

def _load_file(file_path: str|Path):
    audio, sample_rate = sf.read(file_path)
    audio_duration = len(audio) / sample_rate # duration of audio file in seconds
    print("Audio sample rate:", sample_rate, "Hz")
    _print_duration(audio_duration, "Duration of mp3 file: ")
    return audio, sample_rate

def _process_audio(audio: sf.AudioData|sf.AudioData_2d, sample_rate: int, *, time_start: float, time_end: float|None=None, RMS_MOVING_AVG: int|None=None, dBFS_FLOOR: float):
    if RMS_MOVING_AVG is None:
            RMS_MOVING_AVG = round(sample_rate / 100)
    
    # trim audio and convert to ndarray
    audio_duration = len(audio) / sample_rate
    if (time_end is None):
        time_end = audio_duration

    if not (0 <= time_start < time_end <= audio_duration):
        raise ValueError(f"Input must meet the following criteria:\n0 <= time_start < time_end <= audio_duration\n0 <= {time_start} < {time_end} <= {audio_duration}")

    idx_start = int(time_start * sample_rate)
    if time_end == audio_duration:
        idx_end = len(audio)
    else:
        idx_end = int(time_end * sample_rate)

    if idx_start >= idx_end:
        raise ValueError(f"Audio interval too short after integer conversion of indices: {idx_start=}, {idx_end=}")

    slice_duration = time_end - time_start # duration of audio slice in seconds
    if audio.ndim == 1:
        audio_slice = audio.T[idx_start:idx_end]
    else:
        audio_slice = audio.T[0,idx_start:idx_end]
    t_slice = np.linspace(0, slice_duration, len(audio_slice))

    if (idx_start != 0) or (idx_end != len(audio)):
        _print_duration(slice_duration, "---------------------------------\nDuration of trimmed mp3 file: ")

    # calculate moving RMS envelope of the audio signal and convert amplitude to decibel (dB)
    audio_slice_rms =  np.sqrt(np.convolve(audio_slice**2, np.ones(RMS_MOVING_AVG)/RMS_MOVING_AVG, mode="same"))
    audio_slice_dBFS = 20 * np.log10(np.maximum(audio_slice_rms, 10**(dBFS_FLOOR / 20))) # convert amplitude to decibel (dBFS)
    return audio_slice_dBFS, t_slice #, audio_slice_rms

def _print_duration(audio_duration, start_text: str = "") -> None:  
    print(f'{start_text}{np.floor(audio_duration/(60*60)):.0f}hr {np.floor(audio_duration/60):.0f}min {round(audio_duration%60, ndigits=1)}sec (={np.round(audio_duration, decimals=1)} seconds)')

def _count_below_threshold(data: np.ndarray, threshold: float, min_length: int = 1):
    """
    Counts the number of consecutive datapoints below a certain threshold and returns the starting index and corresponding length for all segments that exceed the minimum length.

    Args:
        data: Numpy array containing datapoints.
        threshold: Maximum allowable value against which the datapoints are compared. Float value.
        min_length: Minimum length of segments (i.e. number of consecutive datapoints below threshold). Integer value defaulting to 1.
    
    Returns:
        segment_starts: Numpy array containing of starting indices for segments below threshold exceeding the minimum segment length.
        segment_lengths: Numpy array containing containing number of consecutive datapoints below threshold for each corresponding segment. 
    """
    is_below_threshold = data <= threshold # list of bool to find the values below or exactly at the threshold
    transitions = is_below_threshold[1:] != is_below_threshold[:-1] # find all transitions in bool value changes (True -> False and vice versa)
    transitions_with_markers = np.concat([[is_below_threshold[0]], transitions, [is_below_threshold[-1]]]) # add start and end markers in order to calculate the difference in indices; if the first value is "False", a null marker is inserted
    transition_indices = np.flatnonzero(transitions_with_markers) # returns the indices of all bool value transitions; now the first index will always be the start of a run of True values
    transition_lengths = np.diff(transition_indices) # obtains the lengths of runs of consecutive bool values (diff between transition indices)
    
    # removing data for all "False" runs and their corresponding indices
    true_indices = transition_indices[::2]
    true_lengths = transition_lengths[::2]

    # removing segments that are shorter than the minimum length
    segment_starts = true_indices[true_lengths>=min_length]
    segment_lengths = true_lengths[true_lengths>=min_length]
    return segment_starts, segment_lengths

def main():
    mp3_file = 'Millionærklubben 2025-01-15 Er kvantecomputere investorernes næste yndlingstema.mp3'
    split_audio(mp3_file, num_chunks=2)

if __name__ == "__main__":
    main()

class AudioSplitter:
    """
    Splits an mp3 audio file containing speech into a number of individual mp3 chunks. Splits are optimized for silent intervals between words.
    
    Args:
        num_chunks: Number of individual chunks. Integer value.
        max_chunk_duration: Maximum duration of each chunk. Float value in seconds.
    """
    def __init__(self, file_path: str|Path, *, num_chunks: int|None=None, max_chunk_duration: float|None=None):
        self.file_path = file_path
        self.audio, self.sample_rate = sf.read(self.file_path)
        self.length = len(self.audio) / self.sample_rate # length of audio file in seconds
        # add option of manually changing inputs

    def plot(self):
        ...

    def preview_audio(self): # add short beep at each split
        ...


###############################################################
# OLD CODE BELOW THIS POINT
###############################################################

# User input
INPUT_TIME = 6*60+5 # seconds
INPUT_DURATION = 16 # seconds
INPUT_RMS = 500     # samples - for calculating moving average
INPUT_THRESHOLD = -60  # dB
INPUT_MINIMUM_LENGTH = 1/10 # seconds

def main_old():
    # Import and read ---------------------------
    audio, samplerate = sf.read('Millionærklubben 2025-01-15 Er kvantecomputere investorernes næste yndlingstema.mp3')

    length = len(audio) / samplerate
    length_min = np.floor(length/60)
    print(f'Length: {np.round(length, decimals=2)} seconds ({np.floor(length/60):.0f} min {round(length%60, ndigits=1)} sec)')
    print('Sample rate:', samplerate, 'Hz')
    # print(audio)

    # Analysis ----------------------------------
    idx_start = INPUT_TIME * samplerate
    idx_end = (INPUT_TIME + INPUT_DURATION) * samplerate

    audio_slice = audio.T[0,idx_start:idx_end]
    t = np.linspace(0, INPUT_DURATION, len(audio_slice))

    audio_slice_rms =  np.sqrt(np.convolve(audio_slice**2, np.ones(INPUT_RMS)/INPUT_RMS, mode="same"))
    audio_slice_dB = 20 * np.log10(audio_slice_rms)

    print(len(audio_slice))
    print(len(audio_slice_rms))

    below_length, below_idxs = count_below_treshold(audio_slice_dB, min_length=INPUT_MINIMUM_LENGTH*samplerate)
    print(len(below_length))
    print(below_length)
    print(len(below_idxs))
    print(below_idxs)

    add_beep(audio_slice, samplerate, below_idxs, below_length)

    plt.rcParams['figure.constrained_layout.use']=True
    # plt.plot(t, audio_slice_dB)
    fig, axes = plt.subplots(2, sharex=True)
    axes: list[Axes]
    # axes[0].plot(t, audio_slice_dB)
    # axes[0].axhline(input_cutoff, c='r', ls=':')
    axes[0].plot(t, audio_slice_dB<INPUT_THRESHOLD)
    axes[0].yaxis.set_ticks([0,1])
    axes[0].set_xlim(0, INPUT_DURATION)
    axes[1].plot(t, audio_slice_dB)
    axes[1].axhline(INPUT_THRESHOLD, c='r', ls=':')

    for lengh, idx in zip(below_length, below_idxs): # zips -> list containing tuples
        axes[1].axvspan(idx/samplerate, (idx+lengh)/samplerate, color=(1, 0, 0, 0.3))
    plt.show()

def count_below_treshold(data: np.ndarray, threshold=INPUT_THRESHOLD, min_length: float = 0):
    data_below_treshold = data < threshold # find values below treshold
    change_bool = data_below_treshold[1:] != data_below_treshold[:-1] # find bool value changes ('edges')
    change_bool_with_markers = np.concat([[data_below_treshold[0]], change_bool, [data_below_treshold[-1]]]) # add start and end markers for calculating difference in indices; if start value is "False", a null marker is inserted
    # print(len(change_bool_with_markers))
    # print(change_bool_with_markers)
    # print('-----')
    change_bool_idxs = np.flatnonzero(change_bool_with_markers) # returns indices of bool value changes
    change_bool_diff = np.diff(change_bool_idxs) # obtain length of each group of bool values
    
    # removing "False" groups/runs and their corresponding indices
    change_bool_true_len = change_bool_diff[::2]
    change_bool_true_idxs = change_bool_idxs[::2]

    return change_bool_true_len[change_bool_true_len>min_length], change_bool_true_idxs[change_bool_true_len>min_length]

def add_beep(audio_data: np.ndarray, samplerate, beep_idx, beep_length):
    length = len(audio_data) / samplerate
    periods = length * 1000 * 2 * np.pi # number of periods for 1 kHz sound wave over duration of data
    beep = np.sin(np.linspace(0, periods, len(audio_data)))

    mask = np.zeros_like(audio_data)
    for lengh, idx in zip(beep_length, beep_idx):
        mask[range(idx, idx+lengh)] = 1

    audio_output = audio_data + beep * mask
    sf.write("bongo.mp3", audio_output, samplerate)

def audio_split_calc(split_idxs, split_lengths, max_chunk_length, max_chunks):
    # TODO:
    # step 1: is it possible to divide into chunks with specified max length?
    # step 2: score splits after lengths and least number of chunks
    ...
