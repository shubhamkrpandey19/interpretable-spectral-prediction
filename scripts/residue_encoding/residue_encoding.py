# %%
import pandas as pd
from Bio import AlignIO
from sklearn.preprocessing import OneHotEncoder

# %% [markdown]
# # Extract residues from alignment file

# %%
#define function to extract residues from the aligned file at specific positions and write to CSV
#position mentioned (in .txt file) based on BR residue indexing and fall within 5 Angstroms around the retinal chromophore
def extract_positions_to_csv(alignment_file, positions_file, output_file):
    
    alignment = AlignIO.read(alignment_file, "fasta")
    print(f"Total sequences read: {len(alignment)}")

    with open(positions_file, 'r') as file:
        positions = [int(line.strip()) for line in file]
    print(f"Positions to extract: {positions}")

    extracted_sequences = []
    for idx, record in enumerate(alignment, start=1):
        try:
            extracted_sequence = ''.join(record.seq[pos - 1] for pos in positions)
            
            row = [idx, extracted_sequence, '']
           
            amino_acid_columns = {pos: '' for pos in positions}
            for pos, amino_acid in zip(positions, extracted_sequence):
                amino_acid_columns[pos] = amino_acid
            
            row.extend([amino_acid_columns.get(pos, '') for pos in positions])
            extracted_sequences.append(row)
        except IndexError as e:
            print(f"Error in sequence {record.id}: {e}")

#create dataframe and write information to CSV file
    df = pd.DataFrame(extracted_sequences)
    df.columns = ['Serial Number', 'Sequence', 'Unfilled'] + [f'Pos {pos}' for pos in positions]

    df.to_csv(output_file, index=False)
    print(f"Total sequences written: {len(extracted_sequences)}")

#input and output file names
alignment_file = "finaldataset_duplicatefree_with5zim.fas"
positions_file = "imp24.txt" # within5A.txt
output_file = "imp24.csv"
extract_positions_to_csv(alignment_file, positions_file, output_file)


# %% [markdown]
# # Encode residue in OHE format

# %%
# First load the dataset
df = pd.read_csv('imp24.csv', encoding='ISO-8859-1')

# Separate the Name column, target variable, and features
names = df.iloc[:, 0] 
target = df.iloc[:, 3] 
features = df.iloc[:, 4:] 

# Introduced method to handle gaps 
# Replace gaps with a placeholder =' GAP'
features.replace(to_replace='-', value='GAP', inplace=True) 

# Enlist all 20 standard amino acids plus the gap placeholder
amino_acids = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y', 'GAP']
categories = [amino_acids] * features.shape[1] 

encoder = OneHotEncoder(categories=categories, sparse_output=False, handle_unknown='ignore')

encoded_features = encoder.fit_transform(features)

encoded_feature_names = encoder.get_feature_names_out(features.columns)
encoded_features_df = pd.DataFrame(encoded_features, columns=encoded_feature_names)

# define function to handle gaps in one-hot encoded 
def handle_gaps(df, original_features):
    for col in original_features.columns:
        
        gap_indices = original_features[col] == 'GAP'
        if gap_indices.any():
            columns_for_pos = [f"{col}_{aa}" for aa in amino_acids]
            df.loc[gap_indices, columns_for_pos] = 0
    return df


encoded_features_df = handle_gaps(encoded_features_df, features)

final_df = pd.concat([names.reset_index(drop=True), target.reset_index(drop=True), encoded_features_df], axis=1)

# Save the final data into CSV file
final_df.to_csv('imp24encoded.csv', index=False)




