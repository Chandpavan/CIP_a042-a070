import PyInstaller.__main__
import os

# Define the paths for your assets
# Format: ('source_path', 'destination_folder_inside_exe')
added_files = [
    ('templates', 'templates'),
    ('master_data.json', '.'),
    ('words.pkl', '.'),
    ('classes.pkl', '.'),
    ('chatbot_model.h5', '.')
]

# Build command
PyInstaller.__main__.run([
    'app.py',                      # Your main script
    '--name=SCSVMV_AI_Assistant',  # The name of your .exe
    '--windowed',                  # Prevents a console from popping up
    '--onefile',                   # Packs everything into one single file
    '--noconfirm',                 # Overwrites existing builds
    *[f'--add-data={src}{os.pathsep}{dst}' for src, dst in added_files]
])