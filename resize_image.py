import os
from PIL import Image

def resize_images_in_folder(main_directory, output_directory, target_size):
    """
    주어진 메인 디렉토리 내의 모든 서브 디렉토리의 이미지를
    지정된 크기로 조정하고 새 디렉토리에 저장합니다.
    
    Args:
        main_directory (str): 원본 이미지가 있는 폴더 경로입니다.
        output_directory (str): 크기 조정된 이미지를 저장할 폴더 경로입니다.
        target_size (tuple): 목표 이미지 크기 (너비, 높이)입니다.
    """
    
    # 출력 디렉토리가 없으면 생성합니다.
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    # 메인 디렉토리 내의 모든 서브 디렉토리를 순회합니다.
    for subdir, _, files in os.walk(main_directory):
        if not files:  # 파일이 없는 디렉토리는 건너뜁니다.
            continue
            
        # 서브 디렉토리 이름을 추출합니다. (예: 'clean', 'noise')
        relative_path = os.path.relpath(subdir, main_directory)
        output_subdir = os.path.join(output_directory, relative_path)
        
        # 출력 서브 디렉토리가 없으면 생성합니다.
        if not os.path.exists(output_subdir):
            os.makedirs(output_subdir)
        
        print(f"'{relative_path}' 폴더의 이미지 크기 조정 중...")

        # 현재 서브 디렉토리의 모든 파일을 순회합니다.
        for file in files:
            # tif 파일만 처리합니다.
            if file.lower().endswith('.tif'):
                input_path = os.path.join(subdir, file)
                output_path = os.path.join(output_subdir, file)
                
                try:
                    # 이미지 파일을 엽니다.
                    img = Image.open(input_path)
                    
                    # 이미지 크기를 조정합니다.
                    resized_img = img.resize(target_size, Image.LANCZOS)
                    
                    # 크기 조정된 이미지를 저장합니다.
                    resized_img.save(output_path)
                    
                    print(f"  -> '{file}' 크기 조정 완료.")
                except Exception as e:
                    print(f"  -> '{file}' 처리 중 오류 발생: {e}")

if __name__ == "__main__":
    # 필요한 경로와 크기를 설정합니다.
    main_directory = "dataset/m1"
    output_directory = "resized_images"
    target_size = (704, 704)
    
    resize_images_in_folder(main_directory, output_directory, target_size)
    print("\n✅ 모든 이미지 크기 조정 및 저장이 완료되었습니다!")