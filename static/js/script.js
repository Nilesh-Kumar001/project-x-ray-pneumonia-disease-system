const xrayFile = document.getElementById("xrayFile");
const previewBox = document.getElementById("previewBox");
const previewImage = document.getElementById("previewImage");

if (xrayFile) {
    xrayFile.addEventListener("change", function () {

        const file = this.files[0];

        if (!file) {
            return;
        }

        // Check image type
        if (!file.type.startsWith("image/")) {
            alert("Please select a valid X-ray image.");
            this.value = "";
            return;
        }

        // Preview image
        const reader = new FileReader();

        reader.onload = function (event) {
            previewImage.src = event.target.result;
            previewBox.style.display = "block";
        };

        reader.readAsDataURL(file);
    });
}