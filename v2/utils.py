import csv
import random
import os
from typing import Union, List, Tuple
from torch.nn import Sequential, Module
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
import shutil

from .FaultListManager import FLManager
from .NeuronFault import NeuronFault
from .WeightFault import WeightFault


def fault_list_gen(
    network,
    modules_to_fault,
    random_seed=0,
    p=0.5,
    e=0.01,
    t=2.58,  # 99% confidence level
    bits=32,
    filename="fault_list.csv",
    PRINT=True,
):
    feature_maps_layer_names = [
        name.replace(".weight", "")
        for name, module in network.named_modules()
        if isinstance(module, modules_to_fault)
    ]

    print(feature_maps_layer_names)

    total_sum_params = 0

    layer_params_list = []

    for name, param in network.named_parameters():
        if len(param.size()) >= 2:
            total_sum_params += param.numel()
            total_params = param.numel()
            layer_params_list.append((name, total_params))

    # -----------------------------------------------------------------------------------------------

    # LIST OF LAYER NAMES AND TOTAL PARAMETERS
    if PRINT:
        print("\nList of Layer Names and Total Parameters:")
    for layer_name, layer_param in layer_params_list:
        if PRINT:
            print(f"Layer: {layer_name}, Total Parameters: {layer_param}")
            total_params = total_params + layer_param

    print(f"total params: {total_params}")

    N = total_sum_params * bits * 2

    print(f"total faults: {N}")

    fault_to_inject = round(N / (1 + e**2 * (N - 1) / (t**2 * p * (1 - p))))

    print(f"fault to inject: {fault_to_inject}")

    faults_to_inject_list = []

    for layer_name, total_params in layer_params_list:
        y = round((total_params * fault_to_inject) / total_sum_params)
        faults_to_inject_list.append((layer_name, y))

    # -----------------------------------------------------------------------------------------------

    # LIST OF FAULTS TO INJECT FOR EACH LAYER
    print("\nList of Faults to Inject for Each Layer:")
    for layer_name, faults_to_inject in faults_to_inject_list:
        if PRINT:
            print(f"Layer: {layer_name}, Faults to Inject: {faults_to_inject}")

    import numpy as np

    # Create a list or dictionary to store layer dimensions as NumPy arrays
    layer_dimensions_list = []

    # Iterate through the named parameters and save the dimensions
    for layer_name, parameters in network.named_parameters():
        if len(parameters.size()) >= 2:
            layer_dimensions = parameters.size()
            layer_dimensions_np = np.array(layer_dimensions)
            layer_dimensions_list.append((layer_name, layer_dimensions_np))

    # -----------------------------------------------------------------------------------------------

    # LIST OF LAYER NAMES AND DIMENSIONS
    print("\nList of Layer Names and Dimensions:")
    for layer_name, dimensions in layer_dimensions_list:
        if PRINT:
            print(f"Layer: {layer_name}, Dimensions: {dimensions}")

    random.seed(random_seed)

    path = os.path.dirname(filename)
    if path == "":
        path = "."
    os.makedirs(path, exist_ok=True)
    csv_filename = filename

    header = ["Injection", "Layer", "TensorIndex", "Bit"]
    counter = 0
    with open(csv_filename, "w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        # Write the header to the CSV file
        csv_writer.writerow(header)

        # Use a set to keep track of generated indices
        used_indices = set()
        # Iterate through each fault to inject for each layer
        row_number = 0
        max_attempts = 1000  # Adjust as needed
        for injection_number, (layer_name, total_params) in enumerate(
            layer_params_list
        ):
            layer_dimensions = next(
                dimensions
                for name, dimensions in layer_dimensions_list
                if name == layer_name
            )
            for _ in range(faults_to_inject_list[injection_number][1]):
                attempts = 0
                while attempts < max_attempts:
                    if len(layer_dimensions) == 4:
                        # Generate random indices within the layer dimensions
                        height_index = random.randint(0, layer_dimensions[0] - 1)
                        width_index = random.randint(0, layer_dimensions[1] - 1)
                        depth_index = random.randint(0, layer_dimensions[2] - 1)
                        channel_index = random.randint(0, layer_dimensions[3] - 1)
                        tensor_index = f"({height_index}, {width_index}, {depth_index}, {channel_index})"
                    elif len(layer_dimensions) == 3:
                        height_index = random.randint(0, layer_dimensions[0] - 1)
                        width_index = random.randint(0, layer_dimensions[1] - 1)
                        depth_index = random.randint(0, layer_dimensions[2] - 1)
                        tensor_index = f"({height_index}, {width_index}, {depth_index})"
                    elif len(layer_dimensions) == 2:
                        height_index = random.randint(0, layer_dimensions[0] - 1)
                        width_index = random.randint(0, layer_dimensions[1] - 1)
                        tensor_index = f"({height_index}, {width_index})"

                    bit_flip = random.randint(0, 31)

                    layer_name_no_weight = layer_name.replace(".weight", "")

                    # Check if the combination of layer_name, tensor_index, and bit_flip is already used
                    index_key = (layer_name_no_weight, tensor_index, bit_flip)
                    if index_key not in used_indices:
                        break  # Break the loop if the combination is unique
                    else:
                        attempts += 1
                        counter = counter + 1

                if attempts == max_attempts:
                    print(
                        f"Could not find a unique combination for {layer_name}. Increase max_attempts if needed."
                    )
                    break

                # Add the combination to the set of used indices
                used_indices.add(index_key)

                # Write the data to the CSV file
                csv_writer.writerow(
                    [row_number, layer_name_no_weight, tensor_index, bit_flip]
                )
                row_number += 1

    print(f"Number of attempted indices: {counter}")
    print(f"Number of duplicate indices: {row_number - len(used_indices)}")
    print(f"Number of unique indices: {len(used_indices)}")
    print(f"CSV file '{csv_filename}' has been created successfully.")


def get_fault_list(
    fault_model: str, fault_list_generator: FLManager, e: float = 0.01, t: float = 2.58
) -> Tuple[Union[List[NeuronFault], List[WeightFault]], List[Module]]:
    """
    Get the fault list corresponding to the specific fault model, using the fault list generator passed as argument
    :param fault_model: The name of the fault model
    :param fault_list_generator: An instance of the fault generator
    :param e: The desired error margin
    :param t: The t related to the desired confidence level
    :return: A tuple of fault_list, injectable_modules. The latter is a list of all the modules that can be injected in
    case of neuron fault injections
    """
    if fault_model == "byzantine_neuron":
        fault_list = fault_list_generator.get_neuron_fault_list()
    elif fault_model == "stuck-at_params":
        fault_list = fault_list_generator.get_weight_fault_list()
    else:
        raise ValueError(f"Invalid fault model {fault_model}")

    injectable_modules = fault_list_generator.injectable_output_modules_list

    return fault_list, injectable_modules


def output_definition(
    test_loader,
    batch_size,
    clean_output_path: str,
    faulty_output_folder: str,
    fault_model: str,
    fi_analysis_path: str,
    ram_limit: bool = False,
    batch_start: int = 0,
    batch_end: int = 13,
):
    masked = 0
    critical = 0
    not_critical = 0
    dataset_size = 0
    output_results_list = []
    batch_info_list = []

    pbar = tqdm(
        test_loader,
        colour="green",
        desc=f"Saving test labels {batch_size}",
        # ncols=shutil.get_terminal_size().columns,
    )

    for batch_id, batch in enumerate(pbar):
        _, label = batch

        # Assuming label is a tensor, convert it to a numpy array
        label_np = label.numpy()

        # Initialize an empty list to store information for each image in the batch
        batch_info = []

        for j in range(len(label_np)):
            image_info = [batch_id, j, label_np[j].item()]
            batch_info.append(image_info)

        # Append batch_info to the batch_info_list
        batch_info_list.extend(batch_info)

        dataset_size += len(label_np)

    batch_info_array = np.array(batch_info_list)

    del test_loader
    del batch_info_list

    # Load clean tensor
    clean_output_path = os.path.join(clean_output_path, "clean_output.npy")

    print("loading clean outputs...")
    loaded_clean_output = np.load(clean_output_path, allow_pickle=True)

    # print(loaded_clean_output.shape)

    # load faulty tensor
    def count_batch(folder, path):
        files = os.listdir(folder)
        files = [f for f in files if os.path.isfile(os.path.join(folder, f))]
        loaded_file = np.load(path)
        n_outputs = loaded_file.shape[2]
        n_faults = loaded_file.shape[0]
        return len(files), n_outputs, n_faults

    # To define these paths check FaultInjectionManager.py to see the faulty output folder path
    batch_folder = os.path.join(faulty_output_folder, fault_model)
    print(f"Searching for batches in directory {batch_folder}")
    batch_path = os.path.join(batch_folder, "batch_0.npy")
    number_of_batch, n_outputs, n_faults = count_batch(batch_folder, batch_path)

    print(f"number of batch: {number_of_batch}")

    # Define the shape of the tensor
    dim1 = n_faults
    dim2 = number_of_batch
    start_batch = 0
    # ram limit
    if ram_limit:
        start_batch = (batch_start,)
        dim2 = batch_endbath_end
    dim3 = int(batch_size)

    # batch_data_list = []
    faulty_tensor_data = np.zeros(
        (n_faults, number_of_batch, dim3, n_outputs), dtype=np.float32
    )

    print("loading faulty outputs")
    for i in tqdm(range(start_batch, dim2)):
        file_name = os.path.join(batch_folder, f"batch_{i}.npy")
        loaded_faulty_output = np.load(file_name)
        # batch_data_list.append(loaded_faulty_output)
        faulty_tensor_data[:, i, : loaded_faulty_output.shape[1], :] = (
            loaded_faulty_output
        )
        del loaded_faulty_output

    print("shape of faulty tensor:", faulty_tensor_data.shape)

    print("faulty outputs loaded")

    os.makedirs(fi_analysis_path, exist_ok=True)

    clean_output_match_counter = 0
    faulty_output_match_counter = 0

    # open the .csv
    with open(f"{fi_analysis_path}/output_analysis.csv", mode="a") as file_csv:
        csv_writer = csv.writer(file_csv)
        if batch_start == 0 or not ram_limit:
            csv_writer.writerow(["fault", "batch", "image", "output"])

        print(f"faults: {n_faults}, batches: {number_of_batch}")

        # inside faults
        for z in tqdm(range(dim1), desc="output definition progress"):
            # inside batches
            for i in range(start_batch, dim2):
                # inside images
                for j in range(min(dim3, loaded_clean_output[i].shape[0])):
                    clean_output_argmax = np.argmax(loaded_clean_output[i][j, :])
                    faulty_output_argmax = np.argmax(faulty_tensor_data[z, i, j, :])

                    clean_output_label = batch_info_array[
                        (batch_info_array[:, 0] == i) & (batch_info_array[:, 1] == j), 2
                    ]
                    faulty_output_match = faulty_output_argmax == clean_output_label

                    if faulty_output_match:
                        faulty_output_match_counter += 1

                    # comparing and save in the .csv the results
                    if np.array_equal(
                        loaded_clean_output[i][j, :], faulty_tensor_data[z, i, j, :]
                    ):
                        masked += 1
                        output_results_list.append("0")
                        csv_writer.writerow([z, i, j, "0"])

                    elif clean_output_argmax == faulty_output_argmax:
                        not_critical += 1
                        output_results_list.append("1")
                        csv_writer.writerow([z, i, j, "1"])

                    else:
                        critical += 1
                        output_results_list.append("2")
                        csv_writer.writerow([z, i, j, "2"])

    del loaded_clean_output
    del faulty_tensor_data

    if ram_limit:
        print("loading csv file...")
        df = pd.read_csv(f"{fi_analysis_path}/output_analysis.csv")
        output_count = df["output"].value_counts()

        masked = output_count[0]
        not_critical = output_count[1]
        critical = output_count[2]

    # print the results
    print(f"total outputs: {masked + not_critical + critical}")
    print("masked:", masked)
    print(f"% masked faults: {100 * masked / (masked + not_critical + critical)} %")
    print("not critical faults:", not_critical)
    print(
        f"% not critical: {100 * not_critical / (masked + not_critical + critical)} %"
    )
    print("SDC-1:", critical)
    print(f"% critical: {100 * critical / (masked + not_critical + critical)} %")
    print(
        f"TOP-1 faulty accuracy: {100 * faulty_output_match_counter / (dataset_size * (n_faults))} %"
    )

    # statistics
    total_outputs = masked + not_critical + critical
    percent_masked = 100 * masked / total_outputs
    percent_not_critical = 100 * not_critical / total_outputs
    percent_critical = 100 * critical / total_outputs

    with open(f"{fi_analysis_path}/fault_statistics.txt", "w") as file:
        file.write(f"total outputs: {total_outputs}\n")
        file.write(f"masked: {masked}\n")
        file.write(f"% masked faults: {percent_masked} %\n")
        file.write(f"not critical faults: {not_critical}\n")
        file.write(f"% not critical: {percent_not_critical} %\n")
        file.write(f"SDC-1: {critical}\n")
        file.write(f"% critical: {percent_critical} %\n")
        file.write(
            f"TOP-1 faulty accuracy: {100 * faulty_output_match_counter / (dataset_size * (n_faults))} %\n"
        )

    if ram_limit:
        del df
        del output_count

    return output_results_list


def csv_summary(
    fi_analysis_path: str,
    fault_list: str,
    output_file: str,
):
    # Specify the input and output file paths
    input_file_path1 = f"{fi_analysis_path}/output_analysis.csv"
    fault_list_path = fault_list
    output_file_path = output_file

    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

    input_file_path2 = fault_list_path

    # Read data from the input CSV file into a DataFrame
    print(f"reading {input_file_path1} ...")
    df = pd.read_csv(input_file_path1)
    print("done")
    print(f"reading FL input file 2 ...")
    df2 = pd.read_csv(input_file_path2)
    print("done")

    masked_list = []
    non_critic_list = []
    critical_list = []

    num_rows = df2.shape[0]
    for i in tqdm(range(num_rows)):
        masked = df[df["fault"] == i]["output"].eq(0).sum()
        masked_list.append(masked)

        non_critic = df[df["fault"] == i]["output"].eq(1).sum()
        non_critic_list.append(non_critic)

        critic = df[df["fault"] == i]["output"].eq(2).sum()
        critical_list.append(critic)

    """
    if SETTINGS.DATASET == "CIFAR10":
        df2["n_injections"] = 10000
    elif SETTINGS.DATASET == "GTSRB":
        df2["n_injections"] = 12630
    elif SETTINGS.DATASET == "CIFAR100":
        df2["n_injections"] = 10000
    """
    df2["masked"] = masked_list
    df2["non_critical"] = non_critic_list
    df2["critical"] = critical_list

    df2.to_csv(output_file_path, index=False)
