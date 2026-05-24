import argparse
from load_dataset_module import LoadDataset
from similarity_module import Similarity
from user_interface_module import UserInterface




def main(dataset_path: str):
    loader = LoadDataset(dataset_path)
    artist_music = loader.load()
    sim = Similarity(artist_music)
    ui = UserInterface(loader, sim)
    ui.run()
    
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Music similarity app')
    parser.add_argument('--data', type=str, default='data.csv', help='Path to data CSV')
    args = parser.parse_args()
    main(args.data)