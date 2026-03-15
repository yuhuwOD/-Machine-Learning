## coco格式
标注包含 `bbox`（边界框）的四个参数：`[x_min, y_min, width, height]`
- `x_min` 和 `y_min` 是边界框的左上角坐标，并且采用**绝对坐标**，即具体像素位置
### `"categories"`
包括了每种类别名称及其对应的class：
```json
{  
    "id": 1, # class 
    "name": "cat",  
    "supercategory": "animals"  
}
```
### `"images"`
包含图片名称，图片大小，注意：**此处的id只表示“第几张图”** 和annotation的id不同
```json
{  
    "id": 188,  
    "license": 1,  
    "file_name": "636_jpg.rf.ed8bac5304de38d3a57f363527fbdbf7.jpg",  
    "height": 640,  
    "width": 640,  
    "date_captured": "2022-07-25T19:03:42+00:00"  
}
```
### `annotation`
根据上方图片的`id`，查找`image_id`即可找到图片的label数据。annotation的id，同样也只表示“是第几个label”
```json
{  
    "id": 330,  
    "image_id": 188,  
    "category_id": 4,  
    "bbox": [  
        0,  
        4,  
        459.5,  
        631.5  
    ],  
    "area": 290174.25,  
    "segmentation": [],  
    "iscrowd": 0  
}
```
## 转换
- `x_center = (x_min + width / 2) / image_width`
- `y_center = (y_min + height / 2) / image_height`
- `width_normalized = width / image_width`
- `height_normalized = height / image_height`