"""Example script to collect data from LeRobot datasets."""
import argparse
import random
from pathlib import Path
import shutil
import os
import numpy as np
import torch
from loguru import logger
import datetime
import boto3
from datetime import UTC
from threading import Thread, Semaphore
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, NamedTuple, Any
from datasets import Dataset, Features, Image, Value
from datetime import UTC, datetime
from huggingface_hub import DatasetInfo, HfApi
import lerobot.datasets.lerobot_dataset as lerobot_dataset
from lerobot.datasets.push_dataset_to_hub.utils import calculate_episode_data_index


MAX_EPISODES = 1_000

def get_save_dataset_directory(save_tmp_directory: Path,
                               repo_id: str):
    
    return save_tmp_directory / repo_id


class FetchedDataContainer:
    def __init__(self, max_unprocessed_datasets: int = 10):
        self.fetched_datasets = dict()
        self.episodes_for_dataset = dict()
        self.dataset_counter = 0
        self.producer_slots = Semaphore(max_unprocessed_datasets)
        self.datasets_semaphor = Semaphore(0)
        self.processing_ended = False

    def add_dataset(self, dataset_name: str):
        self.fetched_datasets[self.dataset_counter] = dataset_name
        self.dataset_counter += 1

    def get_dataset(self) -> Tuple[str, List[int]]:
        min_key = min(self.fetched_datasets.keys())
        
        dataset_id = self.fetched_datasets.pop(min_key)
        episode_indices = self.episodes_for_dataset.pop(dataset_id)
        
        return dataset_id, episode_indices


def dataset_download_job(candidates: List[str], 
                       save_tmp_directory: Path,
                       fetched_data: FetchedDataContainer,
                       n_episodes_percent: float):
    for repo_id in candidates:
        if fetched_data.processing_ended:
            break

        current_save_directory = get_save_dataset_directory(save_tmp_directory,
                                                            repo_id)
        logger.info(f"Loading dataset: {repo_id}")
        fetched_data.producer_slots.acquire()
        
        try:
            meta = lerobot_dataset.LeRobotDatasetMetadata(
                repo_id, root=current_save_directory)
            
            num_episodes = min(meta.total_episodes, MAX_EPISODES)
            # n% of episodes
            num_samples_ep = max(1, int(num_episodes * n_episodes_percent))
            episode_indices = random.sample(range(num_episodes), num_samples_ep)

            logger.info(f"Sampling {num_samples_ep} episodes from {repo_id}")
            logger.info(f"Loading {repo_id}...")


            _ = lerobot_dataset.LeRobotDataset(repo_id,
                root=current_save_directory, 
                episodes=episode_indices) 
            
            logger.info(f"Fetched dataset: {repo_id} successfully")
            fetched_data.episodes_for_dataset[repo_id] = episode_indices
        
        except Exception as e:
            fetched_data.episodes_for_dataset[repo_id] = None
            logger.warning(f"Failed to load {repo_id}: {e}")

        fetched_data.add_dataset(repo_id)
        fetched_data.datasets_semaphor.release()

    return


def filter_datasets_by_date(
    hub_api,
    created_after: Optional[str] = None,
    modified_after: Optional[str] = None,
    created_before: Optional[str] = None,
    modified_before: Optional[str] = None,
    task_categories: Optional[str] = None,
    tags: Optional[List[str]] = None,
    limit: Optional[int] = None,
    sort_by: str = "created_at",
    descending: bool = True) -> list[DatasetInfo]:
    """Filter datasets by creation/modification dates."""

    def parse_date(date_str):
        if date_str is None:
            return None
        return datetime.fromisoformat(date_str.replace("Z", "+00:00")).replace(tzinfo=UTC)

    created_after_dt = parse_date(created_after)
    modified_after_dt = parse_date(modified_after)
    created_before_dt = parse_date(created_before)
    modified_before_dt = parse_date(modified_before)

    datasets = list(hub_api.list_datasets(
        author='lerobot',
        task_categories=task_categories, 
        filter=tags))

    logger.info(f"Got {len(datasets)} datasets to check")

    filtered_datasets = []
    for dataset in datasets:
        if created_after_dt and dataset.created_at < created_after_dt:
            continue
        if created_before_dt and dataset.created_at > created_before_dt:
            continue
        if modified_after_dt and dataset.last_modified < modified_after_dt:
            continue
        if modified_before_dt and dataset.last_modified > modified_before_dt:
            continue
        filtered_datasets.append(dataset)

    if sort_by == "created_at":
        filtered_datasets.sort(key=lambda x: x.created_at, reverse=descending)
    elif sort_by == "last_modified":
        filtered_datasets.sort(key=lambda x: x.last_modified, reverse=descending)
    elif sort_by == "downloads":
        filtered_datasets.sort(key=lambda x: x.downloads or 0, reverse=descending)
    elif sort_by == "likes":
        filtered_datasets.sort(key=lambda x: x.likes or 0, reverse=descending)

    if limit:
        filtered_datasets = filtered_datasets[:limit]

    return filtered_datasets


def get_candidate_datasets(min_episodes: int = 50) -> list[str]:
    api = HfApi()
    logger.info("Listing LeRobot datasets...")

    all_datasets = filter_datasets_by_date(
        api,
        created_after="2024-08-01",
        task_categories="robotics",
        tags=["LeRobot"],
        sort_by="created_at",    
        descending=False,
    )
    return [d.id for d in all_datasets]


class ImageWithCameraKey(NamedTuple):
    img_np: np.ndarray
    camera_key: str


def get_current_cameras_images(item, 
                       camera_keys: List[str]) -> List[ImageWithCameraKey]:
    current_images: List[ImageWithCameraKey] = []
    
    for key in camera_keys:
        img_tensor = item[key]
        if isinstance(img_tensor, torch.Tensor):
            # Convert CHW -> HWC and scale if needed
            img_np = img_tensor.permute(1, 2, 0).numpy()

            if img_np.dtype == np.float32 or img_np.dtype == np.float64:
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = img_np.astype(np.uint8)
            current_images.append(ImageWithCameraKey(img_np=img_np, 
                                                     camera_key=key))

    return current_images


def validate_dataset_and_get_meta(repo_id: str,
                                  min_episodes: int,
                                  max_cameras: int,
                                  save_dataset_directory: Path) -> Tuple:
    try:
        meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id, 
                                                      root=save_dataset_directory)
    except Exception as e:
        logger.warning(f"Skipping {repo_id}: Metadata error: {e}")
        raise ValueError

    if meta.total_episodes < min_episodes:
        logger.debug(f"Not enough episodes in dataset: {meta.total_episodes}")
        raise ValueError
    
    if "task_index" not in meta.features:
        logger.debug("task_index not found in meta.features")
        raise ValueError
    
    # Filter by camera count
    camera_keys = sorted([k for k in meta.features if k.startswith("observation.images.")])

    # Filter by task description
    if meta.tasks is None or len(meta.tasks) == 0:
        logger.debug(f"Skipping {repo_id}: No task descriptions found")
        raise ValueError

    return meta, camera_keys[:max_cameras]


def get_sample(item: Dict, camera_keys: List[str], repo_id: str, 
               ep_idx: int, step_index: int, trajectory_length: int, 
               task_desc: str, max_cameras: int) -> Dict[str, Any]:
    sample = {
        "dataset_id": repo_id,
        "episode_index": ep_idx,
        "step_index": step_index,
        "trajectory_length": trajectory_length,
        "task_description": task_desc,
    }

    current_images: List[ImageWithCameraKey] = get_current_cameras_images(
        item, camera_keys)

    # Map to generic image keys (image_{camera_index})
    for camera_index, image_with_camera in enumerate(current_images):
        sample[f"image_{camera_index}"] = image_with_camera.img_np
        sample[f"camera_key_{camera_index}"] = image_with_camera.camera_key

    for camera_index in range(len(current_images), max_cameras):
        sample[f"image_{camera_index}"] = None
        sample[f"image_{camera_index}"] = None
    
    return sample


def delete_parsed_lerobot_dataset_files(save_dataset_directory: Path):
    if os.path.exists(save_dataset_directory):
        try:
            shutil.rmtree(save_dataset_directory)
            logger.debug(f"Successfully deleted {save_dataset_directory}")
        except PermissionError:
           logger.debug("Error: You do not have permission to delete this.")


def process_dataset_episodes(ds: Dataset,
                             max_datapoints: int,
                             max_cameras: int,
                             repo_id: str,
                             camera_keys: List[str],
                             episode_indices: List[int],
                             datapoints_collected: int):
    episode_data_indices = calculate_episode_data_index(ds.hf_dataset)
    episode_indices = sorted(episode_indices)

    for ep_idx in episode_indices:
        if (max_datapoints is not None 
            and datapoints_collected >= max_datapoints):
            break

        try:
            # Get episode boundaries
            from_idx = int(episode_data_indices["from"][ep_idx].item())
            to_idx = int(episode_data_indices["to"][ep_idx].item())
            length = to_idx - from_idx
            logger.info(f"Checking {ep_idx}: {from_idx} to {to_idx}")
        except Exception as e:
            logger.error(f"ERROR: {episode_indices} {ep_idx}")
            break

        for index in range(from_idx, to_idx):
            if (max_datapoints is not None 
                and datapoints_collected >= max_datapoints):
                break

            try:
                item = ds[index]
            except Exception as e:
                logger.error(f"Error reading index {index} from {repo_id}: {e}")
                break

            task_desc = item["task"]
            step_index = index - from_idx
            sample = get_sample(item, camera_keys, repo_id, ep_idx, step_index,
                                length, task_desc, max_cameras)

            datapoints_collected += 1
            yield sample
    
    return datapoints_collected


def process_dataset_generator(dataset_ids: list[str],
        fetch_data: FetchedDataContainer,
        # n_episodes_percent: float,
        max_cameras: int = 3,
        max_datapoints: Optional[int] = None,
        min_episodes: int = 50, 
        save_tmp_directory: Optional[Path] = None):
    
    datapoints_collected = 0
    
    for _ in dataset_ids:
        if (max_datapoints is not None 
            and datapoints_collected >= max_datapoints):
            break
        
        fetch_data.datasets_semaphor.acquire()
        fetch_data.producer_slots.release()
        
        repo_id, episode_indices = fetch_data.get_dataset()
        save_dataset_directory = get_save_dataset_directory(save_tmp_directory,
                                                            repo_id)

        if episode_indices is None:
            logger.info(f"{fetch_data.datasets_semaphor}=")
            logger.info(f"{fetch_data.producer_slots}=")
            delete_parsed_lerobot_dataset_files(save_dataset_directory)
            continue

        logger.info(f"Inspecting {repo_id}...")

        try:
           meta, camera_keys = validate_dataset_and_get_meta(repo_id=repo_id, 
                min_episodes=min_episodes, max_cameras=max_cameras,
                save_dataset_directory=save_dataset_directory)
        except Exception as e:
            continue

        logger.info("Validated correctly")

        # Filter by task description
        if meta.tasks is None or len(meta.tasks) == 0:
            logger.debug(f"Skipping {repo_id}: No task descriptions found")
            continue

        try:
            ds = lerobot_dataset.LeRobotDataset(repo_id,
                                                root=save_dataset_directory,
                                                episodes=episode_indices) 
            datapoints_collected = yield from process_dataset_episodes(
            ds, max_datapoints, max_cameras, repo_id, camera_keys,
            episode_indices, datapoints_collected)
        except Exception as e:
            logger.error(f"Failed to load {repo_id}: {e}")
            continue
        
            
        logger.info(f"{fetch_data.datasets_semaphor}=")
        logger.info(f"{fetch_data.producer_slots}=")
        delete_parsed_lerobot_dataset_files(save_dataset_directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect reward model training data from LeRobot datasets.")
    parser.add_argument("--output", type=str, required=True, help="Path to save output parquet dataset")
    parser.add_argument("--n_episodes_percent", type=float, default=0.01, help="Fraction of episodes to sample (e.g. 0.1 for 10%)")
    # Save all frames for episode
    # parser.add_argument("--m_steps", type=float, default=0.01, help="Fraction of steps per episode to sample (e.g. 0.1 for 10%)")
    parser.add_argument("--max_cameras", type=int, default=1, help="Number of cameras to save (if not available, None will be saved)")
    parser.add_argument("--max_datapoints", type=int, default=30_000, help="Maximum number of datapoints to collect (episodes)")
    parser.add_argument("--min_episodes", type=int, default=1, help="Minimum number of episodes to collect")
    parser.add_argument("--tmp_save_path", type=str, default="tmp_dir", help="Path to save temporary files")
    
    args = parser.parse_args()

    candidates = get_candidate_datasets()
    # candidates = ['lerobot/aloha_mobile_cabinet']
    # candidates = ['lerobot/svla_so100_sorting']
    # failing: lerobot/metaworld_mt50
    # candidates = ['lerobot/droid_1.0.1']

    logger.info(f"Found {len(candidates)} potential datasets.")

    tmp_save_directory = Path(args.tmp_save_path)
    tmp_save_directory.mkdir(parents=True, exist_ok=True)


    def generator():
        fetch_data = FetchedDataContainer()
        downloader_thread = Thread(target=dataset_download_job, 
            kwargs={"candidates": candidates, 
                  "save_tmp_directory": tmp_save_directory,
                  "fetched_data": fetch_data,
                  "n_episodes_percent": args.n_episodes_percent})
        downloader_thread.start()

        yield from process_dataset_generator(
            dataset_ids=candidates, 
            fetch_data=fetch_data,
            # n_episodes_percent=args.n_episodes_percent,
            max_cameras=args.max_cameras,
            max_datapoints=args.max_datapoints,
            min_episodes=args.min_episodes,
            save_tmp_directory=tmp_save_directory
        )

    # Define schema conforming to requirements
    features = Features({
        "dataset_id": Value("string"),
        "episode_index": Value("int64"),
        "step_index": Value("int64"),
        "trajectory_length": Value("int64"),
        "task_description": Value("string"),
    })

    for camera_number in range(args.max_cameras):
        features[f"image_{camera_number}"] = Image()
        features[f"camera_key_{camera_number}"] = Value("string")


    logger.info("Starting data collection...")
    ds = Dataset.from_generator(generator, features=features) # num_proc=3
    
    output_path = Path(args.output)
    ds.save_to_disk(str(output_path), max_shard_size="1GB")
    logger.info(f"Saved dataset to {output_path}")
