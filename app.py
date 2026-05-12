#import the cv2 library
import cv2 

#loading the haar case algorithm file into alg variable
alg = "D:/projects/face_detection/haarcascade_frontalface_default.xml"

#passing the algorithm to opencv
haar_cascade = cv2.CascadeClassifier(alg)

#checking cascade classifier is exists
if haar_cascade.empty():
    print("ERROR: File haarcascade tidak ditemukan!")
    exit()

#loading the image path into file_name variable - replace "insert_ur_image_here" with the path to ur image
file_name = "D:/projects/face_detection/image copy.png"

#reading the image 
img = cv2.imread(file_name)

#cheecking image is exists or not
if img is None:
    print(f"ERROR: Gambar tidak ditemukan di {file_name}")
    exit()

#creating a black and white version of the image
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#detecting the faces 
faces = haar_cascade.detectMultiScale(
    gray_img, scaleFactor = 1.05, minNeighbors = 5, minSize = (100,100)
)


i = 0
# for each face detected
for x, y, w, h, in faces:
    #crop the image to select only the face
    cropped_img = img[y : y + h, x : x + w]
    #loading  the target  img path into target file naem variable - replace "insert_ur_image_in_here" with the path to ur image
    target_file_name = "stored-faces/" + str(i) + '.jpg'
    cv2.imwrite(
        target_file_name,
        cropped_img,
    )
    i = i + 1;

print(f"Berhasil mendeteksi dan menyimpan {i} wajah")
