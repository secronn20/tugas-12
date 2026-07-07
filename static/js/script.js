function previewImage(event){

    const file = event.target.files[0];

    if(file){

        const reader = new FileReader();

        reader.onload = function(e){

            document.getElementById("preview").src = e.target.result;

        }

        reader.readAsDataURL(file);

        document.getElementById("filename").innerHTML = file.name;

    }

}

function showLoading(){

    document.getElementById("loading").style.display = "block";

}