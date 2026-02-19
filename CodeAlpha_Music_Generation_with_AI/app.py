import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from music21 import stream, note, chord

# Load model and pitchnames
model = load_model("\music_gen_model.keras")
pitchnames = np.load("\pitchnames.npy", allow_pickle=True)
note_to_int = {n:i for i, n in enumerate(pitchnames)}

sequence_length = 100

def generate_music(seed_notes, num_notes=500):
    # Convert seed notes to integers
    pattern = [note_to_int[n] for n in seed_notes.split()]
    prediction_output = []

    for _ in range(num_notes):
        x_input = np.reshape(pattern, (1, len(pattern), 1))
        x_input = x_input / float(len(pitchnames))
        prediction = model.predict(x_input, verbose=0)
        index = np.argmax(prediction)
        result = pitchnames[index]
        prediction_output.append(result)
        pattern.append(index)
        pattern = pattern[1:]

    # Convert to MIDI
    offset = 0
    output_notes = []
    for pattern in prediction_output:
        if '.' in pattern or pattern.isdigit():
            chord_notes = [note.Note(int(n)) for n in pattern.split('.')]
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            output_notes.append(new_note)
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_fp = "generated_song.mid"
    midi_stream.write('midi', fp=midi_fp)
    return midi_fp

# Gradio Interface
iface = gr.Interface(
    fn=generate_music,
    inputs=[gr.Textbox(label="Seed Notes (space-separated)")],
    outputs=[gr.File(label="Download Generated MIDI")]
)

iface.launch()
